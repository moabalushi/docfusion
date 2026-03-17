from __future__ import annotations

import re
from typing import Iterable, List, Tuple

# Normalized bbox space is 0-1000; y=0 is top. Only lines in top 40% can be vendor.
TOP_VENDOR_Y_MAX = 400

_VENDOR_SUFFIX_RE = re.compile(
    r"(?:SDN|SON|SIN|SDM)\.?\s*(?:BHD|EHD)\.?|S/B|S/3|\bBHD\b|\bEHD\b|\bSB\b",
    re.IGNORECASE,
)


def _vote_adjacent_vendor_line(
    line_text: str,
    line_key: tuple[int, int, int, int],
    winner_text: str,
    winner_key: tuple[int, int, int, int],
) -> int:
    """
    Score an adjacent line for inclusion in final vendor (0–3).
    +1 vendor suffix; +1 similar font size; +1 both all caps.
    """
    vote = 0
    line_text = (line_text or "").strip()
    winner_text = (winner_text or "").strip()
    if not line_text:
        return 0
    if _VENDOR_SUFFIX_RE.search(line_text):
        vote += 1
    h_line = max(1, line_key[3] - line_key[1])
    h_winner = max(1, winner_key[3] - winner_key[1])
    ratio = h_line / h_winner
    if 0.5 <= ratio <= 2.0:
        vote += 1
    if line_text.isupper() and winner_text.isupper():
        vote += 1
    return vote


def select_vendor_from_groups(
    group_list: Iterable[Tuple[int, List[int], str, str, int, tuple[int, int, int, int]]],
) -> tuple[str | None, list[int], list[int]]:
    """
    Given all groups with voted labels, choose the vendor text and indices:
    - vendor string (cleaned before legal suffix normalization),
    - all_vendor_indices (including adjacent merged lines),
    - winner_vendor_indices (indices of primary vendor line).
    """
    groups = list(group_list)
    vendor_groups = [
        (idx, indices, text, cnt, key)
        for (idx, indices, text, label, cnt, key) in groups
        if label == "S-VENDOR" and key[1] <= TOP_VENDOR_Y_MAX
    ]
    vendor: str | None = None
    winner_vendor_indices: list[int] = []
    all_vendor_indices: list[int] = []
    if not vendor_groups:
        return None, all_vendor_indices, winner_vendor_indices

    vendor_groups.sort(key=lambda x: (-x[3], x[0]))
    _, winner_vendor_indices, v_text, _, winner_key = vendor_groups[0]
    all_vendor_indices = list(winner_vendor_indices)
    vendor = (v_text or "").strip() or None

    if vendor is None:
        return None, all_vendor_indices, winner_vendor_indices

    group_list_by_y = sorted(groups, key=lambda x: (x[5][1], x[5][0]))
    winner_min_idx = vendor_groups[0][0]
    winner_pos = next(
        (i for i, g in enumerate(group_list_by_y) if g[0] == winner_min_idx and g[3] == "S-VENDOR"),
        None,
    )
    if winner_pos is not None and vendor is not None:
        parts_above: list[str] = []
        parts_below: list[str] = []
        parts_above_indices: list[int] = []
        parts_below_indices: list[int] = []
        for adj_pos, label_adj in [(winner_pos - 1, "above"), (winner_pos + 1, "below")]:
            if adj_pos < 0 or adj_pos >= len(group_list_by_y):
                continue
            if label_adj == "below" and _VENDOR_SUFFIX_RE.search(vendor or ""):
                continue
            (min_idx, indices, text, voted_label, voted_count, key) = group_list_by_y[adj_pos]
            if voted_label != "S-VENDOR" or voted_count < 1:
                continue
            line_text = (text or "").strip()
            if not line_text or len(line_text) < 2:
                continue
            vote = _vote_adjacent_vendor_line(line_text, key, vendor, winner_key)
            if vote >= 2:
                if label_adj == "above":
                    winner_words = (vendor or "").strip().split()
                    above_words = line_text.strip().split()
                    if winner_words and above_words and winner_words[0].upper() == above_words[-1].upper():
                        pass
                    else:
                        parts_above.append(line_text)
                        parts_above_indices.extend(indices)
                else:
                    parts_below.append(line_text)
                    parts_below_indices.extend(indices)
        if parts_above or parts_below:
            vendor = " ".join(parts_above) + (" " + vendor if parts_above else vendor) + (
                " " + " ".join(parts_below) if parts_below else ""
            )
            all_vendor_indices = parts_above_indices + list(winner_vendor_indices) + parts_below_indices

    # Optional cleaning and normalization is still performed in aggregation.py,
    # which has access to preprocessing.fields helpers.
    return vendor, all_vendor_indices, list(winner_vendor_indices)

