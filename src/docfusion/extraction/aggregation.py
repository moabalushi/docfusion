"""Bbox grouping, label voting, and one-value-per-field aggregation for extraction.
Date: raw line from S-DATE winner; parse with dateparser (exact substring) or dateutil fallback (fuzzy)."""

from __future__ import annotations

from collections import Counter
from typing import Any

from .date_aggregation import select_date_from_groups
from .total_aggregation import select_total_from_groups
from .vendor_aggregation import select_vendor_from_groups

def _bbox_key(b: list[float]) -> tuple[int, int, int, int]:
    """Stable key for grouping (notebook: group by x0, y0, x1, y1)."""
    if not b or len(b) < 4:
        return (0, 0, 0, 0)
    return (int(round(b[0])), int(round(b[1])), int(round(b[2])), int(round(b[3])))


def aggregate_by_bbox_vote(
    words: list[str],
    bboxes: list[list[float]],
    word_results: list[tuple[int, str, str]],
    *,
    word_total_prob_by_idx: dict[int, float] | None = None,
    word_height_by_idx: dict[int, float] | None = None,
    word_bbox_by_idx: dict[int, tuple[float, float, float, float]] | None = None,
    return_line_results: bool = False,
) -> dict[str, Any]:
    """
    Notebook-style aggregation: group by bbox, vote on label (prefer entity over O),
    then one vendor, one date, one total in doc order.
    """
    n = len(words)
    if n == 0 or not word_results:
        return {"vendor": None, "date": None, "total": None}
    bboxes = bboxes[:n]
    label_by_idx = {i: label for (i, w, label) in word_results if i < n}
    prioritized = {"S-VENDOR", "S-DATE", "S-TOTAL"}

    groups_by_key: dict[tuple[int, int, int, int], list[int]] = {}
    for i in range(n):
        key = _bbox_key(bboxes[i]) if i < len(bboxes) else (0, 0, 0, 0)
        groups_by_key.setdefault(key, []).append(i)

    group_list: list[tuple[int, list[int], str, str, int, tuple[int, int, int, int]]] = []
    for key, indices in groups_by_key.items():
        labels_in_group = [label_by_idx.get(i, "O") for i in indices]
        label_counts = Counter(labels_in_group)
        o_count = label_counts.get("O", 0)
        prioritized_counts = {l: label_counts.get(l, 0) for l in prioritized}
        best_entity_label = max(prioritized_counts, key=prioritized_counts.get)
        best_entity_count = prioritized_counts.get(best_entity_label, 0)

        voted_label = "O"
        voted_count = o_count if label_counts else 0
        if best_entity_label == "S-VENDOR":
            if best_entity_count >= 1 and best_entity_count >= o_count:
                voted_label, voted_count = best_entity_label, best_entity_count
        elif best_entity_label in {"S-DATE", "S-TOTAL"}:
            if best_entity_count >= 1:
                voted_label, voted_count = best_entity_label, best_entity_count

        sorted_idx = sorted(indices)
        group_text = " ".join([words[i] for i in sorted_idx])
        group_list.append((min(indices), sorted_idx, group_text, voted_label, voted_count, key))

    group_list.sort(key=lambda x: x[0])

    if return_line_results:
        line_results: list[dict[str, Any]] = []
        for (min_idx, indices, text, label, cnt, key) in group_list:
            x0, y0, x1, y1 = key
            line_results.append({
                "min_word_idx": int(min_idx),
                "bbox": [int(x0), int(y0), int(x1), int(y1)],
                "line": text,
                "label": label,
                "count": int(cnt),
            })

    vendor, all_vendor_indices, winner_vendor_indices = select_vendor_from_groups(group_list)

    date_groups = [
        (idx, indices, text, cnt)
        for (idx, indices, text, label, cnt, _key) in group_list
        if label == "S-DATE"
    ]
    date, winner_date_indices = select_date_from_groups(date_groups)

    total_candidates: list[dict[str, Any]] | None = [] if return_line_results else None
    total_str, winner_total_indices = select_total_from_groups(
        group_list,
        words=words,
        word_total_prob_by_idx=word_total_prob_by_idx or {},
        word_height_by_idx=word_height_by_idx or {},
        word_bbox_by_idx=word_bbox_by_idx or {},
        debug_candidates_out=total_candidates,
    )

    if vendor is not None:
        try:
            from docfusion.preprocessing.fields import strip_vendor_license
            vendor = strip_vendor_license(vendor)
        except Exception:
            pass
        if vendor is not None:
            try:
                from docfusion.preprocessing.fields import normalize_vendor_legal_suffix
                vendor = normalize_vendor_legal_suffix(vendor)
            except Exception:
                pass

    out: dict[str, Any] = {
        "vendor": vendor,
        "date": date,
        "total": total_str,
        "winner_vendor_indices": all_vendor_indices,
        "winner_date_indices": winner_date_indices,
        "winner_total_indices": winner_total_indices,
    }
    if return_line_results:
        out["line_results"] = line_results
        out["total_candidates"] = total_candidates or []
    return out
