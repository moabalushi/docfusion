"""
Line-level grouping of OCR words (notebook-style granularity).
Words on the same text line share one bbox for that line.
"""

from __future__ import annotations


def group_words_into_lines(
    words: list[str],
    bboxes: list[list[float]],
    y_threshold_ratio: float = 0.5,
) -> list[list[float]]:
    """
    Group words into lines by y-position; assign each word the bbox of its line.
    Returns list of bboxes (one per word), each the line's [x0, y0, x1, y1].
    Matches notebook granularity: all words in a line share the same bbox.
    """
    if not words or not bboxes or len(bboxes) < len(words):
        return list(bboxes[: len(words)]) if bboxes else []

    n = len(words)
    bboxes = bboxes[:n]

    # y_center, height, x_center for each word
    y_centers = []
    heights = []
    x_centers = []
    for b in bboxes:
        if len(b) >= 4:
            x0, y0, x1, y1 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
            y_centers.append((y0 + y1) / 2)
            heights.append(max(1e-6, y1 - y0))
            x_centers.append((x0 + x1) / 2)
        else:
            y_centers.append(0.0)
            heights.append(20.0)
            x_centers.append(0.0)

    # Median line height for threshold
    sorted_heights = sorted(heights)
    mid = len(sorted_heights) // 2
    median_height = (sorted_heights[mid] + sorted_heights[mid - 1]) / 2 if mid else (sorted_heights[0] if sorted_heights else 20.0)
    threshold = y_threshold_ratio * median_height

    # Sort by (y_center, x_center) for reading order
    indices = list(range(n))
    indices.sort(key=lambda i: (y_centers[i], x_centers[i]))

    # Group into lines: same line if y_center within threshold of first word in line
    lines: list[list[int]] = []
    current_line: list[int] = [indices[0]]
    line_y = y_centers[indices[0]]

    for k in range(1, len(indices)):
        i = indices[k]
        if abs(y_centers[i] - line_y) <= threshold:
            current_line.append(i)
        else:
            lines.append(current_line)
            current_line = [i]
            line_y = y_centers[i]
    if current_line:
        lines.append(current_line)

    # Line bbox = union of word bboxes in the line
    line_bbox_by_idx: dict[int, list[float]] = {}
    for group in lines:
        valid = [bboxes[j] for j in group if len(bboxes[j]) >= 4]
        if not valid:
            line_bbox = [0.0, 0.0, 100.0, 20.0]
        else:
            line_bbox = [
                min(b[0] for b in valid),
                min(b[1] for b in valid),
                max(b[2] for b in valid),
                max(b[3] for b in valid),
            ]
        for j in group:
            line_bbox_by_idx[j] = line_bbox

    return [line_bbox_by_idx.get(i, bboxes[i][:4] if len(bboxes[i]) >= 4 else [0, 0, 100, 20]) for i in range(n)]
