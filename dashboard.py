"""
Streamlit dashboard: upload receipt image → OCR + extraction → show image with highlighted fields.
Run: streamlit run dashboard.py
"""

from __future__ import annotations

import sys
import os
from pathlib import Path

# Ensure package is importable (src layout: docfusion lives in src/docfusion)
ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import streamlit as st
from PIL import Image, ImageDraw

import pandas as pd

from docfusion.config import PROJECT_ROOT
from docfusion.ocr import create_predictor, run_ocr_on_image_bytes
from docfusion.extraction import ExtractionModel
from docfusion.pipeline import predict_single_document


# Colors for bounding boxes (R, G, B)
BOX_COLORS = {
    "S-VENDOR": (59, 130, 246),    # blue
    "S-DATE": (34, 197, 94),       # green
    "S-TOTAL": (234, 179, 8),     # amber
    "O": (156, 163, 175),         # gray (optional, can skip)
}


def _vendor_word_indices_from_text(vendor: str | None, words: list[str]) -> list[int]:
    """Match vendor string words to OCR words in order; return word indices for drawing."""
    if not vendor or not words:
        return []
    vendor_words = vendor.strip().split()
    if not vendor_words:
        return []
    indices: list[int] = []
    remaining = list(vendor_words)
    for i, w in enumerate(words):
        if not remaining:
            break
        if w == remaining[0]:
            indices.append(i)
            remaining.pop(0)
    return indices


def _date_word_indices_from_line(indices: list[int], words: list[str]) -> list[int]:
    """
    Refine a "date line" word-index list into only the indices that likely form the actual date
    (e.g. '10/12/2024'), not the whole line (e.g. 'Date: 10/12/2024 14:33').

    The model aggregation returns `winner_date_indices` as the full winning group/line indices.
    For visualization we tighten it by regex-matching a date-like substring inside the joined line text,
    then mapping the match span back to token indices.
    """
    if not indices or not words:
        return []

    tokens = [words[i] for i in indices if 0 <= i < len(words)]
    if not tokens:
        return []

    # Join tokens with single spaces and build a char-span map back to token indices.
    joined_parts: list[str] = []
    spans: list[tuple[int, int, int]] = []  # (start_char, end_char, original_word_idx)
    cursor = 0
    for word_idx, tok in zip([i for i in indices if 0 <= i < len(words)], tokens):
        if joined_parts:
            joined_parts.append(" ")
            cursor += 1
        start = cursor
        joined_parts.append(tok)
        cursor += len(tok)
        end = cursor
        spans.append((start, end, word_idx))

    line_text = "".join(joined_parts)

    # Date-like substring patterns (keep in sync with the extraction logic intent).
    import re

    date_re = re.compile(
        r"\d{1,2}/\d{1,2}/\d{2,4}|"
        r"\d{1,2}-\d{1,2}-\d{2,4}|"
        r"\d{4}-\d{1,2}-\d{1,2}|"
        r"\d{1,2}\s+[A-Za-z]{3,9}\s+\d{2,4}|"
        r"\d{1,2}\.\d{1,2}\.\d{2,4}|"
        r"\d{8}",
        re.IGNORECASE,
    )

    m = date_re.search(line_text)
    if not m:
        # Fallback: pick only "date-ish" tokens (digits/month words) instead of whole line.
        month_re = re.compile(
            r"^(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?$",
            re.IGNORECASE,
        )
        keep: list[int] = []
        for i in indices:
            if not (0 <= i < len(words)):
                continue
            w = (words[i] or "").strip()
            if any(ch.isdigit() for ch in w) or month_re.match(w):
                keep.append(i)
        return keep or list(indices)

    match_start, match_end = m.span()
    refined: list[int] = []
    for s, e, word_idx in spans:
        # Any overlap between token span and match span -> include token.
        if e > match_start and s < match_end:
            refined.append(word_idx)
    return refined or list(indices)


def _group_indices_by_line(indices: list[int], bboxes: list[list[float]]) -> list[list[int]]:
    """Group word indices by line (same y band); each group = one line."""
    if not indices or not bboxes:
        return []
    # Use rounded y0 as line key so words on same line share a group
    lines: dict[int, list[int]] = {}
    for i in indices:
        if i >= len(bboxes):
            continue
        b = bboxes[i]
        if len(b) < 4:
            continue
        y0 = int(round(b[1] / 5)) * 5  # round to ~5px bands
        lines.setdefault(y0, []).append(i)
    # Sort by y so order is top-to-bottom; return list of index lists
    return [lines[y] for y in sorted(lines.keys())]


def draw_boxes_on_image(
    image: Image.Image,
    word_results: list[tuple[int, str, str]],
    bboxes: list[list[float]],
    one_box_per_line: bool = True,
) -> Image.Image:
    """Draw bounding boxes on image. If one_box_per_line, merge word boxes into one per line."""
    img = image.copy()
    if img.mode != "RGB":
        img = img.convert("RGB")
    draw = ImageDraw.Draw(img, "RGBA")
    if one_box_per_line:
        # Group by label, then by line; draw one union box per line
        by_label: dict[str, list[int]] = {}
        for word_idx, _word, label in word_results:
            if label == "O":
                continue
            by_label.setdefault(label, []).append(word_idx)
        for label, indices in by_label.items():
            color = BOX_COLORS.get(label, (128, 128, 128))
            line_groups = _group_indices_by_line(indices, bboxes)
            for line_indices in line_groups:
                x0s = [bboxes[i][0] for i in line_indices if i < len(bboxes) and len(bboxes[i]) >= 4]
                y0s = [bboxes[i][1] for i in line_indices if i < len(bboxes) and len(bboxes[i]) >= 4]
                x1s = [bboxes[i][2] for i in line_indices if i < len(bboxes) and len(bboxes[i]) >= 4]
                y1s = [bboxes[i][3] for i in line_indices if i < len(bboxes) and len(bboxes[i]) >= 4]
                if not x0s:
                    continue
                x0, y0 = int(min(x0s)), int(min(y0s))
                x1, y1 = int(max(x1s)), int(max(y1s))
                draw.rectangle([x0, y0, x1, y1], fill=(*color, 40), outline=(*color, 255), width=3)
    else:
        for word_idx, _word, label in word_results:
            if word_idx >= len(bboxes) or label == "O":
                continue
            color = BOX_COLORS.get(label, (128, 128, 128))
            x0, y0, x1, y1 = bboxes[word_idx][:4]
            x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
            draw.rectangle([x0, y0, x1, y1], fill=(*color, 40), outline=(*color, 255), width=3)
    return img


@st.cache_resource
def load_ocr_predictor():
    return create_predictor(None)


@st.cache_resource
def load_extraction_model(model_dir: str):
    path = Path(model_dir)
    if not path.exists():
        return None
    return ExtractionModel(model_dir=path)


def main():
    st.set_page_config(page_title="Receipt Extractor", layout="wide")
    st.title("Receipt extraction dashboard")
    st.markdown("Upload a receipt image to run OCR and extract **vendor**, **date**, and **total**.")

    # Production default: keep debug UI hidden unless explicitly enabled.
    if "debug_enabled" not in st.session_state:
        st.session_state.debug_enabled = False

    # Production: keep model path out of the UI.
    # Override with env var if needed (e.g. in Docker/K8s): DOCFUSION_MODEL_DIR=/models/extraction_model
    model_dir = os.environ.get(
        "DOCFUSION_MODEL_DIR",
        str(PROJECT_ROOT / "work" / "pipeline" / "extraction_model"),
    )

    # Warm up expensive resources on page load so the first upload is fast.
    # These functions are cached, so they only do real work once per app process.
    st.sidebar.divider()
    st.sidebar.subheader("Status")
    with st.sidebar.spinner("Loading OCR engine…"):
        try:
            predictor = load_ocr_predictor()
            st.sidebar.success("OCR engine loaded")
        except Exception:
            predictor = None
            st.sidebar.error("OCR engine failed to load")

    with st.sidebar.spinner("Loading extraction model…"):
        try:
            model = load_extraction_model(model_dir)
        except Exception:
            model = None
        if model is None:
            st.sidebar.warning("Extraction model not loaded (path missing or invalid)")
        else:
            st.sidebar.success("Extraction model loaded")

    st.sidebar.divider()
    if st.sidebar.button(
        "Toggle debug tables",
        help="Show/hide debugging tables (line-level aggregation, total candidates).",
        width="stretch",
    ):
        st.session_state.debug_enabled = not st.session_state.debug_enabled
    if st.session_state.debug_enabled:
        st.sidebar.caption("Debug tables are enabled.")

    uploaded = st.file_uploader("Upload receipt image", type=["jpg", "jpeg", "png"], key="receipt")
    if not uploaded:
        st.info("Upload an image to begin.")
        return

    try:
        image_bytes = uploaded.read()
        image = Image.open(uploaded).convert("RGB")
    except Exception:
        st.error("Could not read the uploaded image. Please try a different file.")
        return
    img_w, img_h = image.size

    with st.spinner("Running OCR…"):
        try:
            if predictor is None:
                predictor = load_ocr_predictor()
            words, bboxes = run_ocr_on_image_bytes(
                predictor, image_bytes, page_width=img_w, page_height=img_h
            )
        except Exception:
            st.error("OCR failed on this image. Please try another image or check server logs.")
            return

    if not words or not bboxes:
        st.warning("No text detected on the image.")
        st.image(image, width="stretch")
        return

    if model is None:
        st.error(f"Extraction model not found at: {model_dir}")
        st.caption("Train first with: python run.py train --train-dir dummy_data/train --work-dir work/pipeline")
        col1, col2 = st.columns(2)
        with col1:
            st.image(image, width="stretch")
        with col2:
            st.write("**OCR words (no extraction):**")
            st.text(" ".join(words[:100]) + (" …" if len(words) > 100 else ""))
        return

    # Same logic as mass prediction: predict_single_document does trim, line grouping, extract.
    with st.spinner("Extracting fields…"):
        try:
            # We always compute line-level outputs; they are only displayed when debug is enabled.
            result = predict_single_document(
                words,
                bboxes,
                img_w,
                img_h,
                model,
                return_word_level=True,
                return_line_level=True,
            )
        except Exception:
            st.error("Field extraction failed on this image. Please try another image or check server logs.")
            return

    vendor = result.get("vendor")
    date = result.get("date")
    total = result.get("total")
    line_results = result.get("line_results") or []
    total_candidates = result.get("total_candidates") or []

    # Vendor drawing: use indices derived from extracted vendor text so concatenated lines are highlighted.
    vendor_indices = _vendor_word_indices_from_text(vendor, words)
    if not vendor_indices:
        vendor_indices = result.get("winner_vendor_indices") or []
    winner_date_indices = result.get("winner_date_indices") or []
    # Date aggregation returns the full winning line indices; refine to the actual date substring for drawing.
    date_indices = _date_word_indices_from_line(list(winner_date_indices), words)
    winner_total_indices = result.get("winner_total_indices") or []
    winner_results: list[tuple[int, str, str]] = []
    for i in vendor_indices:
        if i < len(words):
            winner_results.append((i, words[i], "S-VENDOR"))
    for i in date_indices:
        if i < len(words):
            winner_results.append((i, words[i], "S-DATE"))
    for i in winner_total_indices:
        if i < len(words):
            winner_results.append((i, words[i], "S-TOTAL"))

    # Draw boxes only for winning lines (extracted fields), not every model-predicted candidate.
    annotated = draw_boxes_on_image(image, winner_results, bboxes[: len(words)])

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Receipt with highlighted fields")
        st.image(annotated, width="stretch")
        st.caption("Blue: Vendor · Green: Date · Amber: Total")

    with col2:
        st.subheader("Extracted fields")
        st.markdown(f"**Vendor:** {vendor or '—'}")
        st.markdown(f"**Date:** {date or '—'}")
        st.markdown(f"**Total:** {total or '—'}")

    if st.session_state.debug_enabled:
        st.subheader("Debug tables")

        with st.expander("Line-level aggregation (notebook-style vote table)", expanded=False):
            if not line_results:
                st.info("No line-level results returned.")
            else:
                only_entities = st.checkbox("Show entity lines only (hide O)", value=True)
                df = pd.DataFrame(line_results)
                if only_entities and "label" in df.columns:
                    df = df[df["label"] != "O"]
                # Helpful sorting: doc order, then by vote strength
                if "min_word_idx" in df.columns:
                    df = df.sort_values(["min_word_idx", "count"], ascending=[True, False])
                st.dataframe(df, width="stretch", hide_index=True)

        with st.expander("Total candidates (debug: values and scores)", expanded=False):
            if not total_candidates:
                st.info("No candidates available (try enabling line-level output).")
            else:
                dfc = pd.DataFrame(total_candidates)
                # Keep the most useful columns first (others still shown after).
                preferred = [
                    "score",
                    "text",
                    "value",
                    "conf",
                    "kw_boost",
                    "cur_boost",
                    "value_boost",
                    "font_height",
                    "font_boost",
                    "max_decimal_boost",
                    "summary_penalty",
                    "top3_penalty",
                    "multi_decimal_penalty",
                    "rounding_boost",
                    "last_total_line_boost",
                    "forbidden_penalty",
                    "cash_minus_change_boost",
                    "on_cash_line",
                    "line_y0",
                    "line_text",
                    "word_indices",
                ]
                cols = [c for c in preferred if c in dfc.columns] + [c for c in dfc.columns if c not in preferred]
                dfc = dfc[cols]
                if "score" in dfc.columns:
                    dfc = dfc.sort_values(["score", "value"], ascending=[False, False])
                st.dataframe(dfc, width="stretch", hide_index=True)

    with st.expander("Legend"):
        st.markdown("- **Blue** box: Vendor / company name")
        st.markdown("- **Green** box: Date")
        st.markdown("- **Amber** box: Total amount")


if __name__ == "__main__":
    main()
