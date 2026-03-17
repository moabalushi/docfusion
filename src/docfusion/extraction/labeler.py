"""
Assign token-level labels from ground-truth fields for training.
Date/total: notebook-style (line-level GT match, one per doc by max bbox area, then S-filter).
Vendor: unchanged from original — word-level only (any word matching vendor + S-filter), no line-level gate.
"""

from __future__ import annotations

from difflib import SequenceMatcher
from datetime import datetime
from typing import Any
import re

try:
    from dateutil.parser import ParserError, parse as dateutil_parse
except ImportError:  # pragma: no cover - optional dependency
    dateutil_parse = None  # type: ignore[assignment]
    ParserError = Exception  # type: ignore[assignment]

_YEAR_MIN, _YEAR_MAX = 1990, 2030
_DATE_DEFAULT = datetime(2005, 1, 1)

# Notebook: word must match entity token above this ratio to keep S-* label
S_MATCH_RATIO = 0.7
# Notebook: line word must match entity token above this ratio for assign_line_label
LINE_ENTITY_RATIO = 0.8

# Label set for token classification (vendor, date, total, other)
LABEL_TO_ID = {"O": 0, "S-VENDOR": 1, "S-DATE": 2, "S-TOTAL": 3}
ID_TO_LABEL = {v: k for k, v in LABEL_TO_ID.items()}
NUM_LABELS = len(LABEL_TO_ID)


def _normalize_for_match(s: str) -> str:
    """Lowercase, collapse spaces, remove punctuation for matching."""
    if not s:
        return ""
    import re
    s = re.sub(r"[^\w\s]", " ", str(s).lower())
    return " ".join(s.split())


def _tokenize_entity(value: str | None) -> list[str]:
    """Tokenize entity value for matching (notebook: entity_set = value.split())."""
    if value is None:
        return []
    normalized = _normalize_for_match(value)
    return normalized.split() if normalized else []


def _parse_date_to_canonical(s: str | None) -> str | None:
    """
    Parse date string to canonical YYYY-MM-DD for matching, similar to compare_predictions:
    - Prefer ISO YYYY-MM-DD,
    - Then dateutil with dayfirst=True,
    - Then a simple numeric DD/MM/YYYY or DD-MM-YY fallback.
    """
    if s is None or not str(s).strip():
        return None
    raw = str(s).strip()
    # 1) Already YYYY-MM-DD
    import re
    m_iso = re.search(r"(\\d{4})-(\\d{1,2})-(\\d{1,2})", raw)
    if m_iso:
        yr, mon, day = int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))
        if _YEAR_MIN <= yr <= _YEAR_MAX and 1 <= mon <= 12 and 1 <= day <= 31:
            try:
                return datetime(yr, mon, day).strftime("%Y-%m-%d")
            except ValueError:
                try:
                    return datetime(yr, mon, min(day, 28)).strftime("%Y-%m-%d")
                except ValueError:
                    pass

    # 2) dateutil with dayfirst=True (handles DD/MM/YYYY, DD-MM-YY, \"12 MAR 2018\", etc.)
    if dateutil_parse is not None:
        try:
            dt = dateutil_parse(
                raw,
                fuzzy=True,
                dayfirst=True,
                default=_DATE_DEFAULT,
            )
            if _YEAR_MIN <= dt.year <= _YEAR_MAX:
                return dt.strftime("%Y-%m-%d")
        except (ParserError, ValueError, TypeError, OverflowError):
            pass

    # 3) Simple numeric DD/MM/YYYY or DD-MM-YY (dayfirst)
    m = re.search(r"(\\d{1,2})[/\\-](\\d{1,2})[/\\-](\\d{2,4})", raw)
    if m:
        day, m_num, y = int(m.group(1)), int(m.group(2)), m.group(3)
        yr = int(y)
        if yr < 100:
            yr += 2000 if yr < 50 else 1900
        if _YEAR_MIN <= yr <= _YEAR_MAX and 1 <= m_num <= 12 and 1 <= day <= 31:
            try:
                return datetime(yr, m_num, day).strftime("%Y-%m-%d")
            except ValueError:
                try:
                    return datetime(yr, m_num, min(day, 28)).strftime("%Y-%m-%d")
                except ValueError:
                    pass
    return None


def _assign_line_label(line: str, fields: dict[str, Any]) -> str:
    """
    Notebook assign_line_label for date and total only. Vendor is handled at word-level (unchanged).

    For DATE we prefer comparing canonical calendar dates:
    - Parse GT date string to YYYY-MM-DD,
    - Parse line text to YYYY-MM-DD,
    - Line is DATE if both parse and are equal.
    Falls back to token-based matching when parsing fails.
    """
    line_set = line.replace(",", "").strip().split()
    if not line_set:
        return "O"
    entity_types = [
        ("date", "S-DATE"),
        ("total", "S-TOTAL"),
    ]
    date_gt = (fields.get("date") or "").strip()
    date_gt_canonical = _parse_date_to_canonical(date_gt) if date_gt else None

    for key, label in entity_types:
        entity_val = (fields.get(key) or "").strip()
        if not entity_val:
            continue
        # DATE: canonical date equality (robust to format variation)
        if key == "date" and date_gt_canonical is not None:
            line_canonical = _parse_date_to_canonical(line)
            if line_canonical is not None and line_canonical == date_gt_canonical:
                return label
        entity_set = entity_val.replace(",", "").strip().split()
        if not entity_set:
            continue
        matches_count = 0
        for line_word in line_set:
            if any(SequenceMatcher(a=line_word, b=b).ratio() > LINE_ENTITY_RATIO for b in entity_set):
                matches_count += 1
        if matches_count == len(entity_set):
            return label
    return "O"


def _parse_total_to_float(s: str | None) -> float | None:
    """Parse a money-like string to float using tolerant separators."""
    if s is None:
        return None
    raw = str(s).strip()
    if not raw:
        return None
    neg = False
    if raw.startswith("(") and raw.endswith(")"):
        neg = True
        raw = raw[1:-1].strip()
    raw = raw.replace(" ", "")
    raw = re.sub(r"[^\d\.,\-]", "", raw)
    if not raw:
        return None
    if raw.startswith("-"):
        neg = True
        raw = raw[1:]

    last_dot = raw.rfind(".")
    last_comma = raw.rfind(",")
    if last_dot >= 0 and last_comma >= 0:
        dec_sep = "." if last_dot > last_comma else ","
    elif last_dot >= 0:
        dec_sep = "."
    elif last_comma >= 0:
        dec_sep = ","
    else:
        dec_sep = None

    if dec_sep is None:
        digits = re.sub(r"[^\d]", "", raw)
        if not digits:
            return None
        try:
            val = float(int(digits))
        except Exception:
            return None
        return -val if neg else val

    thousands_sep = "," if dec_sep == "." else "."
    raw2 = raw.replace(thousands_sep, "").replace(dec_sep, ".")
    if raw2.count(".") > 1:
        head, tail = raw2.rsplit(".", 1)
        raw2 = head.replace(".", "") + "." + tail
    try:
        val = float(raw2)
    except Exception:
        return None
    return -val if neg else val


def _word_char_spans(line_words: list[str]) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    pos = 0
    for w in line_words:
        start = pos
        end = start + len(w)
        spans.append((start, end))
        pos = end + 1
    return spans


def _bbox_key(b: list[float]) -> tuple[int, int, int, int]:
    """Stable key for grouping (notebook: group by x0, y0, x2, y2)."""
    if not b or len(b) < 4:
        return (0, 0, 0, 0)
    return (int(round(b[0])), int(round(b[1])), int(round(b[2])), int(round(b[3])))


def _bbox_area_notebook(bbox: list[float]) -> float:
    """Notebook: area = (x2 - x0) + (y2 - y0) for choosing single DATE/TOTAL."""
    if not bbox or len(bbox) < 4:
        return 0.0
    w = float(bbox[2]) - float(bbox[0])
    h = float(bbox[3]) - float(bbox[1])
    return max(0, w + h)


def _word_matches_entity(word: str, entity_value: str, threshold: float = S_MATCH_RATIO) -> bool:
    """Notebook: S-DATE only if word matches some token in entity above threshold."""
    if not entity_value or not word:
        return False
    word_norm = _normalize_for_match(word)
    if not word_norm:
        return False
    entity_tokens = _tokenize_entity(entity_value)
    if not entity_tokens:
        return word_norm in _normalize_for_match(entity_value) or word in entity_value
    for token in entity_tokens:
        if SequenceMatcher(a=word_norm, b=token).ratio() >= threshold:
            return True
        if word_norm in token or token in word_norm:
            return True
    if word in entity_value or entity_value.find(word) >= 0:
        return True
    return False



def assign_word_labels_from_fields(
    words: list[str],
    fields: dict[str, Any],
    bboxes: list[list[float]] | None = None,
) -> list[str]:
    """
    Notebook-style: group words by bbox (lines), assign line label by GT match;
    one DATE and one TOTAL per doc (max bbox area); then per-word S-filter (SequenceMatcher).
    """
    vendor = (fields.get("vendor") or "").strip()
    date_raw = (fields.get("date") or "").strip()
    total_raw = (fields.get("total") or "").strip()
    total_gt_val = _parse_total_to_float(total_raw)
    n = len(words)
    bboxes = (bboxes or [])[:n]

    # Group by bbox (line)
    groups_by_key: dict[tuple[int, int, int, int], list[int]] = {}
    for i in range(n):
        key = _bbox_key(bboxes[i]) if i < len(bboxes) else (0, 0, 0, 0)
        groups_by_key.setdefault(key, []).append(i)

    # Line-level labels: date from assign_line_label; total from numeric-canonical matching to GT.
    line_label_by_key: dict[tuple[int, int, int, int], str] = {}
    line_area_by_key: dict[tuple[int, int, int, int], float] = {}
    total_span_indices_by_key: dict[tuple[int, int, int, int], set[int]] = {}
    for key, indices in groups_by_key.items():
        sorted_idx = sorted(indices)
        line_words = [words[i] for i in sorted_idx if i < n]
        line_text = " ".join(line_words)
        raw_label = _assign_line_label(line_text, fields)
        if raw_label == "S-DATE":
            line_label_by_key[key] = "DATE"
        else:
            line_label_by_key[key] = "O"

        if total_gt_val is not None and line_words:
            lower = line_text.lower()
            has_total_kw = ("total" in lower) or ("grand total" in lower) or ("amount due" in lower) or ("balance" in lower) or ("net total" in lower) or ("الإجمالي" in lower) or ("المجموع" in lower)
            has_tender_kw = ("cash" in lower) or ("paid" in lower) or ("visa" in lower) or ("master" in lower) or ("card" in lower)
            has_tax_kw = any(k in lower for k in ["gst", "vat", "tax", "قيمة", "ضريبة"])
            has_subtotal_kw = ("subtotal" in lower) or ("sub total" in lower)
            if (has_tax_kw or has_subtotal_kw) and not (has_total_kw or has_tender_kw):
                pass
            else:
                money_re = re.compile(r"\(?-?\s*\d{1,3}(?:[.,\s]\d{3})*(?:[.,]\d{2})\)?|\(?-?\s*\d+(?:[.,]\d{2})\)?")
                spans = _word_char_spans(line_words)
                for m in money_re.finditer(line_text):
                    val = _parse_total_to_float(m.group(0))
                    if val is None:
                        continue
                    if abs(float(val) - float(total_gt_val)) <= 0.01:
                        m_start, m_end = m.span()
                        covered: set[int] = set()
                        for local_i, (ws, we) in enumerate(spans):
                            if we <= m_start or ws >= m_end:
                                continue
                            if local_i < len(sorted_idx):
                                covered.add(sorted_idx[local_i])
                        if covered:
                            line_label_by_key[key] = "TOTAL"
                            total_span_indices_by_key[key] = covered
                            break
        bbox = bboxes[sorted(indices)[0]] if indices and sorted(indices)[0] < len(bboxes) else [0, 0, 0, 0]
        line_area_by_key[key] = _bbox_area_notebook(bbox)

    # One DATE and one TOTAL per doc.
    max_date_key: tuple[int, int, int, int] | None = None
    max_total_key: tuple[int, int, int, int] | None = None
    max_date_area = 0.0
    max_total_area = 0.0
    for key, label in line_label_by_key.items():
        if label == "DATE" and line_area_by_key.get(key, 0) > max_date_area:
            max_date_area = line_area_by_key[key]
            max_date_key = key
        if label == "TOTAL":
            line_text = " ".join(words[i] for i in sorted(groups_by_key.get(key) or []) if i < n).lower()
            has_total_kw = "total" in line_text or "grand total" in line_text or "amount due" in line_text or "balance" in line_text
            has_tender_kw = "cash" in line_text or "paid" in line_text or "card" in line_text or "visa" in line_text or "master" in line_text
            pref = 2 if has_tender_kw else (1 if has_total_kw else 0)
            area = line_area_by_key.get(key, 0.0)
            score = (pref * 1e6) + area
            if score > max_total_area:
                max_total_area = score
                max_total_key = key

    # Final line labels: only the chosen DATE and TOTAL lines keep their label
    final_line_label: dict[tuple[int, int, int, int], str] = {}
    for key, label in line_label_by_key.items():
        if label == "DATE":
            final_line_label[key] = "DATE" if key == max_date_key else "O"
        elif label == "TOTAL":
            final_line_label[key] = "TOTAL" if key == max_total_key else "O"
        else:
            final_line_label[key] = label

    vendor_tokens = set(_tokenize_entity(vendor))

    # Word-level: date/total from line label + S-filter; vendor unchanged (word-level match + S-filter only)
    out: list[str] = []
    for i, w in enumerate(words):
        w_norm = _normalize_for_match(w)
        key = _bbox_key(bboxes[i]) if i < len(bboxes) else (0, 0, 0, 0)
        line_label = final_line_label.get(key, "O")

        # Date: only from line label + S-filter (notebook-style)
        if line_label == "DATE":
            out.append("S-DATE" if _word_matches_entity(w, date_raw) else "O")
            continue
        # Total: label full amount span on the chosen TOTAL line.
        if line_label == "TOTAL":
            span = total_span_indices_by_key.get(key) or set()
            out.append("S-TOTAL" if i in span else "O")
            continue
        # Vendor: original word-level logic (no line gate) — any word matching vendor + S-filter
        if vendor_tokens and (w_norm in vendor_tokens or any(w_norm in t or t in w_norm for t in vendor_tokens)):
            out.append("S-VENDOR" if _word_matches_entity(w, vendor) else "O")
            continue
        if vendor and (w in vendor or vendor.find(w) >= 0):
            out.append("S-VENDOR" if _word_matches_entity(w, vendor) else "O")
            continue
        out.append("O")

    return out
