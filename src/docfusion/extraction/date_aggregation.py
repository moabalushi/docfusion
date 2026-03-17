from __future__ import annotations

import re
from datetime import datetime
from typing import Iterable, List, Tuple

import dateparser
from dateutil.parser import ParserError, parse as dateutil_parse

_YEAR_MIN, _YEAR_MAX = 1990, 2030
_DATE_DEFAULT = datetime(2005, 1, 1)
_DEFAULT_DATE_ONLY = _DATE_DEFAULT.date()

# Train-style date patterns: extract first match so we don't parse invoice numbers or amounts
_DATE_CANDIDATE_RE = re.compile(
    r"\d{1,2}/\d{1,2}/\d{2,4}|"
    r"\d{1,2}-\d{1,2}-\d{2,4}|"
    r"\d{4}-\d{1,2}-\d{1,2}|"
    r"\d{1,2}\s+[A-Za-z]{3,9}\s+\d{2,4}|"
    r"\d{1,2}\.\d{1,2}\.\d{2,4}|"
    r"\d{8}",
    re.IGNORECASE,
)
# Numeric slash/dash for explicit dayfirst/monthfirst tries and OCR fixes
_DATE_NUMERIC_RE = re.compile(r"(\d{1,2})[/\-](\d{1,2})[/\-](\d{2,4})")


def _strip_date_prefix(text: str) -> str:
    """Remove leading 'Date:', 'date :', etc. so 'Date:10/10/17' parses."""
    if not text:
        return text
    text = text.strip()
    m = re.match(
        r"^(?:date|inv\.?\s*date|invoice\s*date)\s*:\s*",
        text,
        re.IGNORECASE,
    )
    return text[m.end() :].strip() if m else text


def _normalize_year(y: int) -> int | None:
    """Map 2- or 3-digit year to full year in [_YEAR_MIN, _YEAR_MAX]."""
    if _YEAR_MIN <= y <= _YEAR_MAX:
        return y
    if y < 100:
        if y < 50:
            return 2000 + y
        return 1900 + y
    if 200 <= y <= 209:  # OCR truncation 2018->201, 2019->202
        return 2017 + (y - 200)  # 200->2017, 201->2018, 202->2019
    if 190 <= y <= 199:
        return 1900 + (y - 190)
    return None


def _fix_ocr_month(m: int) -> list[int]:
    """If month > 12, return candidates: 34->[4], 33->[3] (OCR 0 missing)."""
    if 1 <= m <= 12:
        return [m]
    if 30 <= m <= 39:
        return [m - 30]
    return []


def _parse_date_from_line(text: str) -> str | None:
    """
    Parse a date from a line. Prefer regex-extracted date substring (DD/MM/YYYY with dayfirst=True)
    to avoid parsing invoice numbers; reject default (2005-01-01) as noise.
    """
    if not text or not text.strip():
        return None
    text = text.strip()
    if not re.search(r"\d", text):
        return None
    candidates = [text, _strip_date_prefix(text)]

    def _valid(dt: datetime | None) -> bool:
        if dt is None:
            return False
        if not (_YEAR_MIN <= dt.year <= _YEAR_MAX):
            return False
        if dt.date() == _DEFAULT_DATE_ONLY:
            return False
        return True

    # 1) Try regex: extract first date-like substring and parse with dayfirst=True (DD/MM/YYYY)
    for raw in candidates:
        if not raw:
            continue
        m = _DATE_CANDIDATE_RE.search(raw)
        if m:
            span = m.group(0)
            try:
                dt = dateutil_parse(span, fuzzy=False, dayfirst=True, default=_DATE_DEFAULT)
                if _valid(dt):
                    return dt.strftime("%Y-%m-%d")
            except (ParserError, ValueError, TypeError, OverflowError):
                pass
            try:
                dt = dateutil_parse(span, fuzzy=True, dayfirst=True, default=_DATE_DEFAULT)
                if _valid(dt):
                    return dt.strftime("%Y-%m-%d")
            except (ParserError, ValueError, TypeError, OverflowError):
                pass

    # 2) dateparser (exact substring) with dayfirst
    for raw in candidates:
        if not raw:
            continue
        try:
            results = dateparser.search.search_dates(raw, settings={"DATE_ORDER": "DMY"})
            if results:
                for date_string, dt in results:
                    if _valid(dt):
                        out = (date_string or "").strip()
                        if out:
                            return out
        except Exception:
            pass

    # 3) dateutil fuzzy on regex-extracted span only (not full line), so e.g. "3004" is not used as month
    for raw in candidates:
        if not raw:
            continue
        m = _DATE_CANDIDATE_RE.search(raw)
        if not m:
            continue
        span = m.group(0)
        try:
            dt = dateutil_parse(span, fuzzy=True, dayfirst=True, default=_DATE_DEFAULT)
            if _valid(dt):
                return dt.strftime("%Y-%m-%d")
        except (ParserError, ValueError, TypeError, OverflowError):
            continue

    # 4) Numeric with OCR/year fixes: dayfirst then monthfirst; 201->2018; month 34->4
    for raw in candidates:
        if not raw:
            continue
        mn = _DATE_NUMERIC_RE.search(raw)
        if not mn:
            continue
        a, b, y_str = int(mn.group(1)), int(mn.group(2)), mn.group(3)
        y_clean = re.sub(r"\D", "", y_str)
        y_int = int(y_clean) if y_clean else 0
        yr = _normalize_year(y_int) if y_int else None
        if yr is None and _YEAR_MIN <= y_int <= _YEAR_MAX:
            yr = y_int
        if yr is None:
            continue
        for (day, month) in [(a, b), (b, a)]:
            if 1 <= month <= 12 and 1 <= day <= 31:
                try:
                    dt = datetime(yr, month, day)
                    if _valid(dt):
                        return dt.strftime("%Y-%m-%d")
                except ValueError:
                    pass
        for month_cand in _fix_ocr_month(b):
            if 1 <= a <= 31:
                try:
                    dt = datetime(yr, month_cand, a)
                    if _valid(dt):
                        return dt.strftime("%Y-%m-%d")
                except ValueError:
                    pass
        for month_cand in _fix_ocr_month(a):
            if 1 <= b <= 31:
                try:
                    dt = datetime(yr, month_cand, b)
                    if _valid(dt):
                        return dt.strftime("%Y-%m-%d")
                except ValueError:
                    pass
    return None


def select_date_from_groups(
    date_groups: Iterable[Tuple[int, List[int], str, int]],
) -> tuple[str | None, list[int]]:
    """
    Given groups labeled S-DATE, choose the winner line and return:
    - parsed date (YYYY-MM-DD or raw line if parse fails),
    - winner_date_indices.
    """
    winner_date_indices: list[int] = []
    date_value: str | None = None
    groups = list(date_groups)
    if not groups:
        return None, winner_date_indices
    groups.sort(key=lambda x: (-x[3], x[0]))
    _, winner_date_indices, d_text, _ = groups[0]
    raw_line = (d_text or "").strip()
    parsed = _parse_date_from_line(raw_line)
    if parsed and str(parsed).strip():
        date_value = parsed
    else:
        date_value = raw_line or None
    return date_value, list(winner_date_indices)

