"""Load LayoutLMv3 for token classification from local paths."""

from __future__ import annotations

from pathlib import Path


def load_layoutlmv3_for_token_classification_offline(
    model_dir: Path,
    *,
    num_labels: int,
):
    """Load LayoutLMv3ForTokenClassification from a local directory (config + weights)."""
    from transformers import LayoutLMv3ForTokenClassification

    return LayoutLMv3ForTokenClassification.from_pretrained(
        str(model_dir),
        num_labels=int(num_labels),
    )
