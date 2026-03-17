"""
LayoutLMv3-based token classification for vendor, date, total extraction.
Dataset, training, and inference. Implementation is split across:
- aggregation: bbox grouping and label voting
- encoding: bbox normalization and tokenization
- model_loader: loading LayoutLMv3 from disk
- dataset: DocumentExtractionDataset and build_extraction_dataset
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from docfusion.config import get_layoutlmv3_base_path, layoutlmv3_base_available
from docfusion.extraction.aggregation import aggregate_by_bbox_vote
from docfusion.extraction.dataset import (
    DocumentExtractionDataset,
    build_extraction_dataset,
)
from docfusion.extraction.encoding import encode_words_boxes, normalize_bbox_to_1000
from docfusion.extraction.labeler import (
    ID_TO_LABEL,
    LABEL_TO_ID,
    NUM_LABELS,
)
from docfusion.extraction.model_loader import load_layoutlmv3_for_token_classification_offline


class ExtractionModel:
    """LayoutLMv3 for token classification; load/save and predict."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        pretrained: str | Path | None = None,
        num_labels: int = NUM_LABELS,
        device: str | None = None,
    ):
        from transformers import LayoutLMv3Tokenizer

        # GPU-only: always use CUDA by default; device argument can override.
        self.device = device or "cuda"
        self.model_dir = Path(model_dir) if model_dir else None
        self.id_to_label = ID_TO_LABEL
        local_base = get_layoutlmv3_base_path()

        if model_dir and Path(model_dir).joinpath("config.json").exists():
            self.model = load_layoutlmv3_for_token_classification_offline(Path(model_dir), num_labels=num_labels)
            self.tokenizer = LayoutLMv3Tokenizer.from_pretrained(str(model_dir))
        elif pretrained is not None:
            path = Path(pretrained) if isinstance(pretrained, str) else pretrained
            if path.exists():
                self.tokenizer = LayoutLMv3Tokenizer.from_pretrained(str(path))
                self.model = load_layoutlmv3_for_token_classification_offline(path, num_labels=num_labels)
            else:
                raise FileNotFoundError(f"Model path not found: {path}")
        elif layoutlmv3_base_available():
            self.tokenizer = LayoutLMv3Tokenizer.from_pretrained(str(local_base))
            self.model = load_layoutlmv3_for_token_classification_offline(local_base, num_labels=num_labels)
        else:
            raise FileNotFoundError(
                f"LayoutLMv3 base not found at {local_base}. Run: python scripts/download_models.py"
            )
        self.model = self.model.to(self.device)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)

    def extract(
        self,
        words: list[str],
        bboxes: list[list[float]],
        img_width: int = 1000,
        img_height: int = 1000,
        pixel_values: Any = None,
        word_height_by_idx: dict[int, float] | None = None,
        word_bbox_by_idx: dict[int, tuple[float, float, float, float]] | None = None,
        return_word_level: bool = False,
        return_line_level: bool = False,
    ) -> dict[str, Any]:
        """
        Run model on one document; return extracted vendor, date, total.
        pixel_values: optional [1, 3, H, W] tensor; if None, a dummy tensor is used.
        If return_word_level=True, adds "word_results": [(word_idx, word, label), ...] for visualization.
        """
        import torch

        if not words:
            out = {"vendor": None, "date": None, "total": None}
            if return_word_level:
                out["word_results"] = []
            return out

        norm_bboxes = [normalize_bbox_to_1000(b, img_width, img_height) for b in bboxes[: len(words)]]
        while len(norm_bboxes) < len(words):
            norm_bboxes.append([0, 0, 100, 20])
        norm_bboxes = norm_bboxes[: len(words)]

        try:
            enc = self.tokenizer(
                words,
                boxes=norm_bboxes,
                return_tensors="pt",
                padding="max_length",
                max_length=512,
                truncation=True,
                is_split_into_words=True,
            )
        except TypeError:
            enc = encode_words_boxes(self.tokenizer, words, norm_bboxes, 512)
        word_ids = enc.pop("word_ids", None)
        if word_ids is None:
            enc = encode_words_boxes(self.tokenizer, words, norm_bboxes, 512)
            word_ids = enc.get("word_ids")
        enc.pop("word_ids", None)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        if pixel_values is not None:
            enc["pixel_values"] = pixel_values.to(self.device) if hasattr(pixel_values, "to") else torch.tensor(pixel_values, device=self.device)
        else:
            enc["pixel_values"] = torch.zeros(1, 3, 224, 224, device=self.device)

        with torch.no_grad():
            logits = self.model(**enc).logits
        pred_ids = logits.argmax(-1).squeeze(0).tolist()
        probs = logits.softmax(dim=-1).squeeze(0)

        word_results: list[tuple[int, str, str]] = []
        word_total_prob_by_idx: dict[int, float] = {}
        if word_ids is not None:
            for word_idx, word in enumerate(words):
                token_idx = next((j for j, w in enumerate(word_ids) if w == word_idx), None)
                if token_idx is None or token_idx >= len(pred_ids):
                    label = "O"
                    word_total_prob_by_idx[word_idx] = 0.0
                else:
                    pred_id = pred_ids[token_idx]
                    label = self.id_to_label.get(pred_id, "O")
                    try:
                        total_id = LABEL_TO_ID.get("S-TOTAL", 0)
                        word_total_prob_by_idx[word_idx] = float(probs[token_idx, total_id].item())
                    except Exception:
                        word_total_prob_by_idx[word_idx] = 0.0
                word_results.append((word_idx, word, label))
        else:
            for i, word in enumerate(words):
                pred_id = pred_ids[i] if i < len(pred_ids) else 0
                label = self.id_to_label.get(pred_id, "O")
                word_results.append((i, word, label))
                try:
                    total_id = LABEL_TO_ID.get("S-TOTAL", 0)
                    word_total_prob_by_idx[i] = float(probs[i, total_id].item()) if i < probs.shape[0] else 0.0
                except Exception:
                    word_total_prob_by_idx[i] = 0.0

        out = aggregate_by_bbox_vote(
            words,
            norm_bboxes,
            word_results,
            word_total_prob_by_idx=word_total_prob_by_idx,
            word_height_by_idx=word_height_by_idx or {},
            word_bbox_by_idx=word_bbox_by_idx or {},
            return_line_results=return_line_level,
        )
        if return_word_level:
            out["word_results"] = word_results
        return out


def _default_data_collator(features: list[dict]) -> dict:
    """Collate batch so pixel_values and other keys are stacked; required for LayoutLMv3 + Trainer."""
    import torch
    batch = {}
    if not features:
        return batch
    keys = features[0].keys()
    for key in keys:
        values = [f[key] for f in features]
        if values[0] is None:
            continue
        if isinstance(values[0], torch.Tensor):
            batch[key] = torch.stack(values, dim=0)
        else:
            batch[key] = values
    return batch


def train_extraction_model(
    train_dataset: DocumentExtractionDataset,
    output_dir: str | Path,
    *,
    tokenizer: Any = None,
    num_epochs: int = 40,
    batch_size: int = 4,
    learning_rate: float = 1e-5,
    eval_fraction: float = 0.1,
    init_model_dir: str | Path | None = None,
) -> Path:
    """
    Train LayoutLMv3 for token classification; save model and tokenizer to output_dir.
    If init_model_dir is set, load from that checkpoint (e.g. stage1); else from layoutlmv3-base.
    Notebook-style: freeze first 8 param tensors, class weights, F1-based best model selection.
    """
    import numpy as np
    import torch
    from transformers import LayoutLMv3Tokenizer, Trainer, TrainingArguments

    class _WeightedLossTrainer(Trainer):
        """Trainer that uses class-weighted CrossEntropy (notebook-style)."""

        def __init__(self, class_weights=None, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._class_weights = class_weights

        def compute_loss(
            self,
            model,
            inputs,
            return_outputs=False,
            num_items_in_batch=None,
        ):
            labels = inputs.get("labels")
            outputs = model(**inputs)
            if labels is not None and self._class_weights is not None:
                loss_fct = torch.nn.CrossEntropyLoss(
                    weight=self._class_weights.to(outputs.logits.device),
                    ignore_index=-100,
                )
                loss = loss_fct(
                    outputs.logits.view(-1, model.config.num_labels),
                    labels.view(-1),
                )
            else:
                loss = outputs.loss
            return (loss, outputs) if return_outputs else loss

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if init_model_dir is not None:
        base_dir = Path(init_model_dir)
        if not (base_dir / "config.json").exists():
            raise FileNotFoundError(f"Init model dir has no config.json: {base_dir}")
        if tokenizer is None:
            tokenizer = LayoutLMv3Tokenizer.from_pretrained(str(base_dir))
        model = load_layoutlmv3_for_token_classification_offline(
            base_dir, num_labels=NUM_LABELS
        )
    else:
        base_dir = get_layoutlmv3_base_path()
        if not layoutlmv3_base_available():
            raise FileNotFoundError(
                f"LayoutLMv3 base not found at {base_dir}. Run: python scripts/download_models.py"
            )
        if tokenizer is None:
            tokenizer = LayoutLMv3Tokenizer.from_pretrained(str(base_dir))
        model = load_layoutlmv3_for_token_classification_offline(
            base_dir, num_labels=NUM_LABELS
        )

    # Notebook-style: freeze first 8 parameter tensors, fine-tune the rest.
    for idx, param in enumerate(model.parameters()):
        param.requires_grad = idx >= 8

    class_weights = torch.tensor([1.0, 5.0, 5.0, 5.0], dtype=torch.float32)

    def compute_metrics(pred):
        from sklearn.metrics import precision_recall_fscore_support
        pred_ids = np.argmax(pred.predictions, axis=-1)
        mask = pred.label_ids != -100
        labels = pred.label_ids[mask]
        preds = pred_ids[mask]
        if len(labels) == 0:
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
        p, r, f1, _ = precision_recall_fscore_support(
            labels, preds, average="weighted", zero_division=0
        )
        return {"precision": float(p), "recall": float(r), "f1": float(f1)}

    n = len(train_dataset)
    if eval_fraction > 0 and n > 10:
        from torch.utils.data import Subset, random_split
        n_eval = max(1, int(n * eval_fraction))
        n_train = n - n_eval
        train_sub, eval_sub = random_split(train_dataset, [n_train, n_eval], generator=torch.Generator().manual_seed(42))
        eval_dataset = eval_sub
    else:
        train_sub = train_dataset
        eval_dataset = None

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        learning_rate=learning_rate,
        save_strategy="epoch",
        save_total_limit=1,
        eval_strategy="epoch" if eval_dataset is not None else "no",
        load_best_model_at_end=eval_dataset is not None,
        metric_for_best_model="f1" if eval_dataset is not None else None,
        greater_is_better=True,
        logging_steps=50,
        remove_unused_columns=False,
    )

    trainer = _WeightedLossTrainer(
        class_weights=class_weights,
        model=model,
        args=training_args,
        train_dataset=train_sub,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics,
        data_collator=_default_data_collator,
    )
    trainer.train()
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    return output_dir


def extract_fields_from_document(
    model: ExtractionModel,
    words: list[str],
    bboxes: list[list[float]],
    img_width: int,
    img_height: int,
) -> dict[str, str | None]:
    """Convenience: run extraction model on one document."""
    return model.extract(words, bboxes, img_width, img_height)
