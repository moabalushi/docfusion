from __future__ import annotations

import re
from dataclasses import asdict, dataclass, replace
from typing import Any, Iterable, Tuple

# ============================================================================
# Scoring / heuristic constants (tune these freely)
# ============================================================================
CONF_WEIGHT = 1.0
TOL = 1e-6

TOTAL_KEYWORD_LINE_BOOST = 0.35
TAX_WITHOUT_TOTAL_PENALTY = -0.25

CURRENCY_MATCH_BOOST = 0.10
CURRENCY_MISMATCH_PENALTY = -0.05

VALUE_GE_1_BOOST = 0.02
VALUE_GE_10_BOOST = 0.02

FONT_HEIGHT_RATIO_FOR_BOOST = 1.15
FONT_BOOST = 0.25

MAX_DECIMAL_BOOST = 0.25
SUMMARY_BELOW_PENALTY = -0.25
TOP3_PENALTY = -0.30
MULTI_DECIMAL_LINE_PENALTY = -0.25
ROUNDING_MAP_BOOST = 0.25
LAST_TOTAL_LINE_BOOST = 0.25
FORBIDDEN_WORD_PENALTY = -0.15
CASH_MINUS_CHANGE_BOOST = 0.45

# Candidate filtering helpers
DATE_LIKE_DECIMAL_SKIP = True
MAX_GAP_TO_TYPICAL_GAP_RATIO = 2.5
MAX_GAP_TO_FONT_HEIGHT_RATIO = 1.75

# If a candidate comes from a line containing any forbidden word, penalize it.
# Keep these lowercase; matching is whole-word-ish where possible.
FORBIDDEN_WORDS: list[str] = [
    "vat",
    "qty",
    "quantity",
    "tax",
    "change",
    "refund",
    "credit",
    "discount",
    "discounted",
    "cash",
]

# ============================================================================
# Regexes / keyword sets
# ============================================================================
_CURRENCY_TOKENS = {
    "sar",
    "aed",
    "qar",
    "omr",
    "bhd",
    "kwd",
    "rm",
    "myr",
    "usd",
    "eur",
    "gbp",
    "$",
    "ريال",
    "ر.س",
    "د.إ",
}

_TOTAL_KEYWORDS = [
    "total",
    "grand total",
    "amount due",
    "balance",
    "invoice total",
    "total due",
    "net total",
    "المجموع",
    "الإجمالي",
    "اجمالي",
    "المبلغ",
]

_TAX_KEYWORDS = [
    "vat",
    "tax",
    "gst",
    "ضريبة",
    "قيمة مضافة",
]

# Finds money-like spans with 2-decimal cents (high recall).
_MONEY_SPAN_RE = re.compile(
    r"(?P<raw>\(?-?\s*\d{1,3}(?:[.,\s]\d{3})*(?:[.,]\d{2})\)?|\(?-?\s*\d+(?:[.,]\d{2})\)?)"
)

# Date-like numeric with two dots (e.g. 23.03.18) that can falsely match a money span.
_DATE_LIKE_RE = re.compile(r"\d{1,2}\.\d{1,2}\.\d{2,4}")

# “Whole word” token matcher helper (we still use re.escape).
def _word_re(token: str) -> re.Pattern[str]:
    return re.compile(rf"\b{re.escape(token)}\b")


# ============================================================================
# Data structures
# ============================================================================
@dataclass(frozen=True)
class _Candidate:
    value: float
    text: str
    score: float
    word_indices: list[int]
    font_height: float
    on_cash_line: bool
    line_text: str
    line_y0: int
    conf: float
    kw_boost: float
    cur_boost: float
    value_boost: float
    font_boost: float
    max_decimal_boost: float
    summary_penalty: float
    top3_penalty: float
    multi_decimal_penalty: float
    rounding_boost: float
    last_total_line_boost: float
    forbidden_penalty: float
    cash_minus_change_boost: float


# ============================================================================
# Parsing utilities
# ============================================================================
def _dominant_currency(words: list[str]) -> str | None:
    counts: dict[str, int] = {}
    for w in words:
        t = str(w).strip().lower()
        if not t:
            continue
        if t in _CURRENCY_TOKENS:
            counts[t] = counts.get(t, 0) + 1
        if t.startswith(("sar", "aed", "rm")):
            # tolerate OCR like "sar."
            key = re.sub(r"[^a-z$ريال\.إسدر]+", "", t)
            if key in _CURRENCY_TOKENS:
                counts[key] = counts.get(key, 0) + 1
    return max(counts.items(), key=lambda kv: kv[1])[0] if counts else None


def _parse_amount(raw: str) -> tuple[float | None, str | None]:
    """Parse money-like string with tolerant separators. Returns (value, canonical_str)."""
    if raw is None:
        return None, None
    s = str(raw).strip()
    if not s:
        return None, None

    neg = False
    if s.startswith("(") and s.endswith(")"):
        neg = True
        s = s[1:-1].strip()
    s = s.replace(" ", "")
    s = re.sub(r"[^\d\.,\-]", "", s)
    if not s:
        return None, None
    if s.startswith("-"):
        neg = True
        s = s[1:]

    last_dot = s.rfind(".")
    last_comma = s.rfind(",")
    if last_dot >= 0 and last_comma >= 0:
        dec_sep: str | None = "." if last_dot > last_comma else ","
    elif last_dot >= 0:
        dec_sep = "."
    elif last_comma >= 0:
        dec_sep = ","
    else:
        dec_sep = None

    # Integer-only case
    if dec_sep is None:
        digits = re.sub(r"[^\d]", "", s)
        if not digits:
            return None, None
        try:
            val = float(int(digits))
        except Exception:
            return None, None
        return (-val if neg else val), str(int(val))

    # Guard against weird “decimal” parts that are not cents.
    parts = s.split(dec_sep)
    if len(parts) >= 2:
        frac = parts[-1]
        if not frac.isdigit() or len(frac) not in {2, 3}:
            digits = re.sub(r"[^\d]", "", s)
            if not digits:
                return None, None
            try:
                val = float(int(digits))
            except Exception:
                return None, None
            return (-val if neg else val), str(int(val))

    thousands_sep = "," if dec_sep == "." else "."
    s2 = s.replace(thousands_sep, "").replace(dec_sep, ".")
    if s2.count(".") > 1:
        head, tail = s2.rsplit(".", 1)
        s2 = head.replace(".", "") + "." + tail
    try:
        val = float(s2)
    except Exception:
        return None, None
    if abs(val) >= 1e10:
        return None, None
    if neg:
        val = -val
    return val, f"{val:.2f}"


def _word_char_spans(words: list[str]) -> list[tuple[int, int]]:
    """Char spans for space-joined words."""
    spans: list[tuple[int, int]] = []
    pos = 0
    for w in words:
        start = pos
        end = start + len(w)
        spans.append((start, end))
        pos = end + 1
    return spans


# ============================================================================
# Candidate extraction helpers
# ============================================================================
def _merge_decimal_tokens(
    line_words: list[str],
    line_word_indices: list[int],
) -> tuple[list[str], list[list[int]]]:
    """
    Merge patterns like "278." + "80" -> "278.80".
    Returns (merged_words, merged_orig_indices).
    """
    merged_words: list[str] = []
    merged_orig_indices: list[list[int]] = []
    i = 0
    while i < len(line_words) and i < len(line_word_indices):
        w = line_words[i]
        idx = int(line_word_indices[i])
        if i + 1 < len(line_words) and i + 1 < len(line_word_indices):
            w_next = str(line_words[i + 1]).strip()
            idx_next = int(line_word_indices[i + 1])
            if (str(w).endswith(".") or str(w).endswith(",")) and re.fullmatch(r"\d{2}", w_next):
                merged_words.append(f"{w}{w_next}")
                merged_orig_indices.append([idx, idx_next])
                i += 2
                continue
        merged_words.append(str(w))
        merged_orig_indices.append([idx])
        i += 1
    return merged_words, merged_orig_indices


def _median_nonneg(xs: list[float]) -> float:
    xs = sorted(x for x in xs if x >= 0)
    return xs[len(xs) // 2] if xs else 0.0


def _typical_gap_px(
    idxs: list[int],
    word_bbox_by_idx: dict[int, tuple[float, float, float, float]],
) -> float:
    gaps: list[float] = []
    for a, b in zip(idxs, idxs[1:]):
        ba = word_bbox_by_idx.get(int(a))
        bb = word_bbox_by_idx.get(int(b))
        if not ba or not bb:
            continue
        gap = float(bb[0] - ba[2])
        if gap >= 0:
            gaps.append(gap)
    gaps.sort()
    return gaps[len(gaps) // 2] if gaps else 0.0


def _line_has_forbidden_word(line_text: str) -> bool:
    lt = (line_text or "").lower()
    for fw in FORBIDDEN_WORDS:
        f = (fw or "").strip().lower()
        if not f:
            continue
        if " " in f:
            if f in lt:
                return True
        else:
            if _word_re(f).search(lt):
                return True
    return False


def _extract_candidates_from_line(
    *,
    line_text: str,
    line_word_indices: list[int],
    line_words: list[str],
    word_total_prob_by_idx: dict[int, float],
    word_height_by_idx: dict[int, float],
    word_bbox_by_idx: dict[int, tuple[float, float, float, float]],
    bbox_key: tuple[int, int, int, int],
    dominant_currency: str | None,
) -> list[_Candidate]:
    if not line_text:
        return []

    text_lower = line_text.lower()
    has_total_kw = any(k in text_lower for k in _TOTAL_KEYWORDS)
    has_tax_kw = any(k in text_lower for k in _TAX_KEYWORDS)
    on_cash_line = "cash" in text_lower
    line_y0 = int(bbox_key[1]) if bbox_key and len(bbox_key) >= 2 else 0

    # Currency token on this line (rough).
    line_currency = None
    for t in re.findall(r"[\w\.\$]+|ريال|ر\.س|د\.إ", line_text, flags=re.IGNORECASE):
        tt = t.strip().lower()
        if tt in _CURRENCY_TOKENS:
            line_currency = tt
            break

    merged_words, merged_orig_indices = _merge_decimal_tokens(line_words, line_word_indices)
    merged_text = " ".join(merged_words)
    spans = _word_char_spans(merged_words)

    typical_gap = _typical_gap_px(line_word_indices, word_bbox_by_idx)

    out: list[_Candidate] = []
    for m in _MONEY_SPAN_RE.finditer(merged_text):
        # Date-like suppression (skip the “23.03” portion inside “23.03.18”).
        if DATE_LIKE_DECIMAL_SKIP and _DATE_LIKE_RE.match(merged_text[m.start() :]):
            continue

        raw = m.group("raw") or ""
        val, canonical = _parse_amount(raw)
        if val is None or canonical is None:
            continue

        # Char span -> merged token indices -> original word indices
        m_start, m_end = m.span()
        covered: list[int] = []
        for local_i, (ws, we) in enumerate(spans):
            if we <= m_start or ws >= m_end:
                continue
            if local_i < len(merged_orig_indices):
                covered.extend(merged_orig_indices[local_i])
        if not covered:
            continue

        probs = [float(word_total_prob_by_idx.get(i, 0.0)) for i in covered]
        conf = sum(probs) / max(1, len(probs))

        heights = [float(word_height_by_idx.get(i, 0.0)) for i in covered]
        font_h = max(heights) if heights else 0.0

        # Reject column breaks when a space is used as thousands separator (qty + price issue).
        if len(covered) >= 2 and re.search(r"\d\s+\d", raw):
            max_gap = 0.0
            for a, b in zip(covered, covered[1:]):
                ba = word_bbox_by_idx.get(int(a))
                bb = word_bbox_by_idx.get(int(b))
                if not ba or not bb:
                    continue
                max_gap = max(max_gap, float(bb[0] - ba[2]))
            if max_gap > 0:
                if (typical_gap > 0 and max_gap >= MAX_GAP_TO_TYPICAL_GAP_RATIO * typical_gap) or (
                    font_h > 0 and max_gap >= MAX_GAP_TO_FONT_HEIGHT_RATIO * font_h
                ):
                    continue

        kw_boost = (TOTAL_KEYWORD_LINE_BOOST if has_total_kw else 0.0) + (
            TAX_WITHOUT_TOTAL_PENALTY if (has_tax_kw and not has_total_kw) else 0.0
        )

        cur_boost = 0.0
        if dominant_currency is not None and line_currency is not None:
            cur_boost = CURRENCY_MATCH_BOOST if line_currency == dominant_currency else CURRENCY_MISMATCH_PENALTY

        value_boost = 0.0
        if val >= 1.0:
            value_boost += VALUE_GE_1_BOOST
        if val >= 10.0:
            value_boost += VALUE_GE_10_BOOST

        score = (CONF_WEIGHT * conf) + kw_boost + cur_boost + value_boost

        out.append(
            _Candidate(
                value=float(val),
                text=str(canonical),
                score=float(score),
                word_indices=list(covered),
                font_height=float(font_h),
                on_cash_line=bool(on_cash_line),
                line_text=line_text,
                line_y0=int(line_y0),
                conf=float(conf),
                kw_boost=float(kw_boost),
                cur_boost=float(cur_boost),
                value_boost=float(value_boost),
                font_boost=0.0,
                max_decimal_boost=0.0,
                summary_penalty=0.0,
                top3_penalty=0.0,
                multi_decimal_penalty=0.0,
                rounding_boost=0.0,
                last_total_line_boost=0.0,
                forbidden_penalty=0.0,
                cash_minus_change_boost=0.0,
            )
        )

    return out


def select_total_from_groups(
    groups: Iterable[Tuple[Any, ...]],
    *,
    words: list[str],
    word_total_prob_by_idx: dict[int, float],
    word_height_by_idx: dict[int, float],
    word_bbox_by_idx: dict[int, tuple[float, float, float, float]],
    debug_candidates_out: list[dict[str, Any]] | None = None,
) -> tuple[str | None, list[int]]:
    """
    Candidate-ranking total selection:
    - Extract money-like spans from *all* lines
    - Score each candidate using model P(S-TOTAL) over the covered words, keywords, and layout priors
    - Return best candidate (canonical string) and its word indices
    """
    group_list = list(groups)
    if not group_list:
        return None, []

    dom_cur = _dominant_currency(words)

    # Document-level context collected while iterating lines.
    all_candidates: list[_Candidate] = []
    fallback_total_lines: list[tuple[int, list[int], str, int]] = []
    has_cash = False
    has_rounding = False
    has_change = False
    cash_line_values: set[float] = set()
    change_line_values: set[float] = set()
    summary_y0: int | None = None
    rounding_val: float | None = None

    for g in group_list:
        # Expected from aggregation.py:
        # (min_idx, sorted_idx, group_text, voted_label, voted_count, key)
        if len(g) < 6:
            continue
        min_idx = int(g[0])
        indices = list(g[1])
        text = str(g[2] or "")
        voted_label = str(g[3] or "O")
        voted_count = int(g[4] or 0)
        key = g[5]
        try:
            bbox_key = (int(key[0]), int(key[1]), int(key[2]), int(key[3]))
        except Exception:
            bbox_key = (0, 0, 0, 0)

        line_words = [words[i] for i in indices if 0 <= i < len(words)]
        line_text = " ".join(line_words).strip() or text.strip()
        lower = line_text.lower()

        if "cash" in lower:
            has_cash = True
        if re.search(r"\bchange\b", lower):
            has_change = True
        if "summary" in lower:
            y0 = int(bbox_key[1]) if len(bbox_key) >= 2 else 0
            summary_y0 = y0 if summary_y0 is None else min(summary_y0, y0)

        if ("rounding" in lower) or re.search(r"\brnd\b", lower) or re.search(r"\bround\b", lower):
            has_rounding = True
            if rounding_val is None:
                ms = re.findall(r"-?\d+(?:[.,]\d{2})", line_text.replace(",", "."))
                if ms:
                    try:
                        rounding_val = float(ms[0])
                    except Exception:
                        rounding_val = None

        if "cash" in lower:
            for raw in re.findall(
                r"\(?-?\s*\d{1,3}(?:[.,\s]\d{3})*(?:[.,]\d{2})\)?|\(?-?\s*\d+(?:[.,]\d{2})\)?",
                line_text,
            ):
                v, _c = _parse_amount(raw)
                if v is not None:
                    cash_line_values.add(float(v))

        if re.search(r"\bchange\b", lower):
            for raw in re.findall(
                r"\(?-?\s*\d{1,3}(?:[.,\s]\d{3})*(?:[.,]\d{2})\)?|\(?-?\s*\d+(?:[.,]\d{2})\)?",
                line_text,
            ):
                v, _c = _parse_amount(raw)
                if v is not None:
                    change_line_values.add(float(v))

        all_candidates.extend(
            _extract_candidates_from_line(
                line_text=line_text,
                line_word_indices=indices,
                line_words=line_words,
                word_total_prob_by_idx=word_total_prob_by_idx,
                word_height_by_idx=word_height_by_idx,
                word_bbox_by_idx=word_bbox_by_idx,
                bbox_key=bbox_key,
                dominant_currency=dom_cur,
            )
        )

        if voted_label == "S-TOTAL":
            fallback_total_lines.append((min_idx, indices, line_text, voted_count))

    # -------------------------
    # Scoring across candidates
    # -------------------------
    if all_candidates:
        tol = TOL
        max_val = max(c.value for c in all_candidates)

        # Top-3 distinct values (descending).
        top3_vals: list[float] = []
        for v in sorted({float(c.value) for c in all_candidates}, reverse=True):
            if all(abs(v - dv) > tol for dv in top3_vals):
                top3_vals.append(v)
            if len(top3_vals) >= 3:
                break

        # Enable TOP3_PENALTY only when non-negative candidates are the strict majority.
        n_all = len(all_candidates)
        n_neg = sum(1 for c in all_candidates if float(c.value) < 0)
        top3_enabled = (n_all > 0) and (n_neg * 2 < n_all)

        # Rounding mapping targets.
        rounding_targets: set[float] = set()
        if rounding_val is not None and abs(rounding_val) > tol:
            values = [float(c.value) for c in all_candidates]
            for a in values:
                b = a + float(rounding_val)
                if any(abs(b - v) <= tol for v in values):
                    rounding_targets.add(b)

        # Cash - Change mapping targets.
        cash_minus_change_targets: set[float] = set()
        if has_cash and has_change and cash_line_values and change_line_values:
            for cash_v in cash_line_values:
                for change_v in change_line_values:
                    cash_minus_change_targets.add(float(cash_v) - float(change_v))

        # Last TOTAL line (before SUMMARY, if present).
        total_line_y0s = [
            int(c.line_y0)
            for c in all_candidates
            if "total" in (c.line_text or "").lower()
            and (summary_y0 is None or int(c.line_y0) < int(summary_y0))
        ]
        last_total_y0 = max(total_line_y0s) if total_line_y0s else None

        # Line candidate count.
        line_key_counts: dict[tuple[int, str], int] = {}
        for c in all_candidates:
            k = (int(c.line_y0), str(c.line_text))
            line_key_counts[k] = line_key_counts.get(k, 0) + 1

        # Median font height (for font boost).
        median_h = _median_nonneg([float(c.font_height) for c in all_candidates])

        boosted: list[_Candidate] = []
        for c in all_candidates:
            extra = 0.0
            font_boost = 0.0
            max_decimal_boost = 0.0
            summary_penalty = 0.0
            top3_penalty = 0.0
            multi_decimal_penalty = 0.0
            rounding_boost = 0.0
            last_total_line_boost = 0.0
            forbidden_penalty = 0.0
            cash_minus_change_boost = 0.0

            if median_h > 0 and c.font_height >= FONT_HEIGHT_RATIO_FOR_BOOST * median_h:
                extra += FONT_BOOST
                font_boost = FONT_BOOST

            # Max-decimal heuristics
            if (not has_cash) and (not has_rounding) and abs(c.value - max_val) <= tol:
                extra += MAX_DECIMAL_BOOST
                max_decimal_boost = MAX_DECIMAL_BOOST
            if has_cash and (not c.on_cash_line) and abs(c.value - max_val) <= tol:
                if any(abs(c.value - v) <= tol for v in cash_line_values):
                    extra += MAX_DECIMAL_BOOST
                    max_decimal_boost = MAX_DECIMAL_BOOST

            # Summary-below penalty
            if summary_y0 is not None and c.line_y0 > summary_y0:
                extra += SUMMARY_BELOW_PENALTY
                summary_penalty = SUMMARY_BELOW_PENALTY

            # Top-3 penalty
            if top3_enabled and top3_vals:
                if not any(abs(c.value - v) <= tol for v in top3_vals):
                    extra += TOP3_PENALTY
                    top3_penalty = TOP3_PENALTY

            # Multi-decimal line penalty
            if line_key_counts.get((int(c.line_y0), str(c.line_text)), 0) > 1:
                extra += MULTI_DECIMAL_LINE_PENALTY
                multi_decimal_penalty = MULTI_DECIMAL_LINE_PENALTY

            # Rounding mapping boost
            if rounding_targets and any(abs(float(c.value) - t) <= tol for t in rounding_targets):
                extra += ROUNDING_MAP_BOOST
                rounding_boost = ROUNDING_MAP_BOOST

            # Last-total-line boost
            if last_total_y0 is not None and int(c.line_y0) == int(last_total_y0):
                if "total" in (c.line_text or "").lower():
                    extra += LAST_TOTAL_LINE_BOOST
                    last_total_line_boost = LAST_TOTAL_LINE_BOOST

            # Cash - Change boost (never boost candidates on cash line)
            if cash_minus_change_targets and (not c.on_cash_line):
                if any(abs(float(c.value) - t) <= tol for t in cash_minus_change_targets):
                    extra += CASH_MINUS_CHANGE_BOOST
                    cash_minus_change_boost = CASH_MINUS_CHANGE_BOOST

            # Forbidden words penalty
            if FORBIDDEN_WORDS and _line_has_forbidden_word(c.line_text):
                extra += FORBIDDEN_WORD_PENALTY
                forbidden_penalty = FORBIDDEN_WORD_PENALTY

            boosted.append(
                replace(
                    c,
                    score=float(c.score + extra),
                    font_boost=float(font_boost),
                    max_decimal_boost=float(max_decimal_boost),
                    summary_penalty=float(summary_penalty),
                    top3_penalty=float(top3_penalty),
                    multi_decimal_penalty=float(multi_decimal_penalty),
                    rounding_boost=float(rounding_boost),
                    last_total_line_boost=float(last_total_line_boost),
                    forbidden_penalty=float(forbidden_penalty),
                    cash_minus_change_boost=float(cash_minus_change_boost),
                )
            )

        best = max(boosted, key=lambda c: c.score)
        if debug_candidates_out is not None:
            debug_candidates_out.clear()
            for c in sorted(boosted, key=lambda x: (-x.score, -x.value, x.line_text)):
                debug_candidates_out.append(asdict(c))
        return best.text, list(best.word_indices)

    # -------------------------
    # Fallback: voted S-TOTAL line
    # -------------------------
    if fallback_total_lines:
        fallback_total_lines.sort(key=lambda x: (-x[3], x[0]))
        _, winner_indices, t_text, _ = fallback_total_lines[0]
        text = (t_text or "").strip()
        if not text:
            return None, list(winner_indices)
        ms = re.findall(r"-?\d+(?:[.,]\d{2})", text.replace(",", "."))
        if ms:
            return ms[-1], list(winner_indices)
        ms2 = re.findall(r"-?\d+(?:[.,]\d+)?", text.replace(",", "."))
        return (ms2[-1] if ms2 else None), list(winner_indices)

    return None, []

