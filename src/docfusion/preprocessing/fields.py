"""Normalize and clean extracted fields (vendor, date, total)."""

from __future__ import annotations

import re
from typing import Any


def normalize_total(s: str | None) -> float | None:
    """Parse total amount: strip RM, $, spaces; handle comma decimal."""
    if s is None or not isinstance(s, str):
        return None
    s = re.sub(r"[RM$\s]", "", s.strip(), flags=re.IGNORECASE)
    s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def normalize_date(s: str | None) -> str | None:
    """Normalize date string (strip only; multiple formats in data)."""
    if s is None or not isinstance(s, str):
        return None
    return s.strip() or None


# Patterns to strip only license/registration fragments (strict: must look like a license).
# Applied repeatedly until no match; then whitespace is collapsed.
# Do not match normal words (e.g. STATIONERY, PHARMACY, HARDWARE, TRADING).
_VENDOR_STRIP_PATTERNS = [
    # ( 121889-W ) or (121889-W) - parens with digits/letters, hyphen, single letter
    re.compile(r"\s*\(\s*[A-Z0-9]+\s*-\s*[A-Z]\s*\)\s*", re.IGNORECASE),
    # (139386 X) - parens with digits, space, single letter
    re.compile(r"\s*\(\s*\d+\s+[A-Z]\s*\)\s*", re.IGNORECASE),
    # 417940-M), or 519537-X) - missing open paren, digits-hyphen-letter then )
    re.compile(r"\s*\d+[A-Z0-9]*-[A-Z]\)\s*\,?\s*", re.IGNORECASE),
    # 273300-0 (GhJ) or 273500-U (JJ) - digits-hyphen-alphanum then (short code)
    re.compile(r"\s*\d+[A-Z0-9]*-[A-Z0-9]\s*\([A-Za-z0-9]{1,4}\)\s*", re.IGNORECASE),
    # 273500-U or 273300-0 - trailing digits-hyphen-letter/digit only
    re.compile(r"\s+\d+[A-Z0-9]*-[A-Z0-9]\s*$", re.IGNORECASE),
    # 9P217928 - trailing alphanumeric that contains at least one digit (registration-style only)
    re.compile(r"\s+(?=[A-Z0-9]*\d)[A-Z0-9]{5,}\s*$", re.IGNORECASE),
]


def strip_vendor_license(vendor: str | None) -> str | None:
    """
    Remove vendor license/registration fragments from vendor name.
    Strips patterns like (1171881-W), (139386 X), ( 121889-W ), 417940-M), 273500-U (JJ), 9P217928.
    Returns cleaned vendor string only (no separate license field).
    """
    if vendor is None or not isinstance(vendor, str):
        return vendor
    s = " ".join(vendor.split()).strip() or None
    if not s:
        return None
    changed = True
    while changed:
        changed = False
        for pat in _VENDOR_STRIP_PATTERNS:
            prev = s
            s = pat.sub(" ", s).strip()
            s = " ".join(s.split())
            if s != prev:
                changed = True
    return s.strip() or None


def normalize_vendor_legal_suffix(s: str | None) -> str | None:
    """
    Fix OCR noise only in the trailing legal form \"... SDN BHD\" / \"S/B\".
    All replacements are suffix-only; do not touch SON, BID, etc. in the middle of names.
    """
    if s is None or not isinstance(s, str):
        return s
    s = s.strip()
    if not s:
        return s
    # Trailing optional space and/or period (preserve after replacement)
    trail = r"(\s*\.?\s*)$"
    # SON BHD → SDN BHD (suffix only: "... SON BHD" or "... SON BHD.")
    s = re.sub(r"\s+SON\s+BHD" + trail, r" SDN BHD\1", s, flags=re.IGNORECASE)
    # SIN BHD → SDN BHD (suffix only)
    s = re.sub(r"\s+SIN\s+BHD" + trail, r" SDN BHD\1", s, flags=re.IGNORECASE)
    # SDM BHD → SDN BHD (suffix only)
    s = re.sub(r"\s+SDM\s+BHD" + trail, r" SDN BHD\1", s, flags=re.IGNORECASE)
    # SDN BID / BUD / BIID / BHII → SDN BHD (only when preceded by SDN and at end)
    s = re.sub(r"SDN\s+(BID|BUD|BIID|BHII)" + trail, r"SDN BHD\2", s, flags=re.IGNORECASE)
    # S/3 → S/B (suffix abbreviation only, e.g. "... MART S/3" → "... MART S/B")
    s = re.sub(r"\s+S/3" + trail, r" S/B\1", s, flags=re.IGNORECASE)
    return " ".join(s.split()).strip() or None


def clean_vendor(s: str | None) -> str | None:
    """Clean vendor name: strip and collapse internal whitespace."""
    if s is None or not isinstance(s, str):
        return None
    return " ".join(s.split()).strip() or None


def clean_record_fields(record: dict) -> dict:
    """Return a cleaned view of record fields (id, vendor, date, total)."""
    fields = record.get("fields") or {}
    return {
        "id": record.get("id"),
        "vendor": clean_vendor(fields.get("vendor")),
        "date": normalize_date(fields.get("date")),
        "total_raw": fields.get("total"),
        "total": normalize_total(fields.get("total")),
    }


def build_cleaned_records(records: list[dict]) -> list[dict]:
    """Build list of cleaned records: id, vendor, date, total, image_path."""
    out = []
    for r in records:
        cleaned = clean_record_fields(r)
        out.append({
            "id": cleaned["id"],
            "vendor": cleaned["vendor"],
            "date": cleaned["date"],
            "total": cleaned["total"],
            "image_path": r.get("image_path"),
        })
    return out
