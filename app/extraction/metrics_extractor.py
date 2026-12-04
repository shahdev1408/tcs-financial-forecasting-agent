"""Layered, evidence-first financial metric extractor.

Extraction order:
1. Deterministic table row matching (when structured tables are extracted)
2. Deterministic line & pattern matching around known financial metric labels
3. Optional LLM-assisted fallback hook (never trusted without verbatim evidence)
"""

import re
from dataclasses import dataclass
from typing import Literal, Protocol

from app.models.financial import (
    CORE_FINANCIAL_METRICS,
    ExtractedMetric,
    GrowthBasis,
    ProcessedFinancialDocument,
    QuarterFinancialReport,
)


class OptionalLLMExtractor(Protocol):
    """Protocol for an optional LLM fallback extractor used only when needed."""

    def extract_metric(
        self,
        metric_name: str,
        document: ProcessedFinancialDocument,
    ) -> ExtractedMetric | None:
        """Attempt to extract a missing metric with verbatim source evidence."""


@dataclass(frozen=True)
class _MetricSpec:
    canonical_name: str
    aliases: tuple[str, ...]
    excluded_phrases: tuple[str, ...]
    kind: Literal["amount", "growth", "margin", "margin_change", "eps"]


_METRIC_SPECS: dict[str, _MetricSpec] = {
    "total_revenue": _MetricSpec(
        canonical_name="total_revenue",
        aliases=(
            "revenue from operations",
            "total revenue from operations",
            "consolidated revenue",
            "total revenue",
            "total income from operations",
            "revenue",
        ),
        excluded_phrases=(
            "growth",
            "yoy",
            "qoq",
            "sequential",
            "change",
            "other income",
            "cost of revenue",
            "constant currency",
            "margin",
            "per share",
            "annualized",
            "ai revenue",
            "full year",
            "fy26",
            "fy 26",
            "fy27",
            "fy 27",
            "fy25",
            "fy 25",
        ),
        kind="amount",
    ),
    "revenue_growth": _MetricSpec(
        canonical_name="revenue_growth",
        aliases=(
            "yoy revenue growth",
            "qoq revenue growth",
            "sequential revenue growth",
            "revenue growth (cc)",
            "constant currency revenue growth",
            "revenue growth",
            "revenue from operations growth",
            "total revenue growth",
        ),
        excluded_phrases=("net profit", "pat", "operating margin", "ebit margin"),
        kind="growth",
    ),
    "net_profit": _MetricSpec(
        canonical_name="net_profit",
        aliases=(
            "profit for the period",
            "net profit after tax",
            "net profit",
            "profit after tax",
            "consolidated net profit",
            "net income",
            "pat",
        ),
        excluded_phrases=(
            "before tax",
            "growth",
            "yoy",
            "qoq",
            "margin",
            "change",
            "per share",
            "net cash",
            "cash from operations",
            "operating cash flow",
            "fy26",
            "fy 26",
            "fy27",
            "fy 27",
            "fy25",
            "fy 25",
        ),
        kind="amount",
    ),
    "net_profit_growth": _MetricSpec(
        canonical_name="net_profit_growth",
        aliases=(
            "yoy net profit growth",
            "qoq net profit growth",
            "net profit growth",
            "pat growth",
            "profit after tax growth",
            "profit growth",
            "net income growth",
        ),
        excluded_phrases=("revenue", "operating margin", "ebit margin", "operating profit"),
        kind="growth",
    ),
    "operating_margin": _MetricSpec(
        canonical_name="operating_margin",
        aliases=(
            "operating profit margin",
            "operating margin",
            "ebit margin",
        ),
        excluded_phrases=(
            "change",
            "expansion",
            "contraction",
            "bps",
            "basis points",
            "fy26",
            "fy 26",
            "fy27",
            "fy 27",
            "fy25",
            "fy 25",
        ),
        kind="margin",
    ),
    "operating_margin_change": _MetricSpec(
        canonical_name="operating_margin_change",
        aliases=(
            "operating margin change",
            "ebit margin change",
            "operating margin expansion",
            "operating margin contraction",
            "margin expansion",
            "margin contraction",
            "margin change",
        ),
        excluded_phrases=("net margin", "gross margin", "net profit margin"),
        kind="margin_change",
    ),
    "operating_profit": _MetricSpec(
        canonical_name="operating_profit",
        aliases=("operating profit", "operating income", "ebit"),
        excluded_phrases=("margin", "growth", "change", "before"),
        kind="amount",
    ),
    "total_contract_value": _MetricSpec(
        canonical_name="total_contract_value",
        aliases=("total contract value", "order book", "tcv"),
        excluded_phrases=("growth", "change"),
        kind="amount",
    ),
    "basic_eps": _MetricSpec(
        canonical_name="basic_eps",
        aliases=("basic eps", "earnings per share (basic)", "earnings per share"),
        excluded_phrases=("diluted", "growth", "change"),
        kind="eps",
    ),
}

_NUMBER_TOKEN_RE = re.compile(
    r"(?P<paren>\()?\s*"
    r"(?P<prefix>₹|INR|Rs\.?|US\$|USD|\$)?\s*"
    r"(?P<sign>[+-])?\s*"
    r"(?P<num>\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)\s*"
    r"(?P<suffix>%|percent|per\s+cent|bps|basis\s+points|percentage\s+points|pp|crores?|cr\.?|millions?|mn|billions?|bn)?\s*"
    r"(?(paren)\)|)",
    re.IGNORECASE,
)


def normalize_unit(
    raw_unit: str | None,
    currency_hint: str | None = None,
    default_unit: str | None = None,
    metric_kind: str = "amount",
) -> str | None:
    """Normalize diverse unit strings into canonical representation."""
    if metric_kind == "margin":
        return "%"
    if metric_kind == "growth":
        return "%"
    if metric_kind == "eps":
        if raw_unit and any(tok in raw_unit.lower() for tok in ("$", "usd")):
            return "USD"
        return "INR"

    token = (raw_unit or "").strip().lower()
    if not token:
        return default_unit

    if token in {"%", "percent", "per cent"}:
        return "%"
    if token in {"bps", "basis point", "basis points"}:
        return "bps"
    if token in {"percentage point", "percentage points", "pp"}:
        return "percentage points"

    has_inr = any(m in token for m in ("₹", "inr", "rs")) or currency_hint == "INR"
    has_usd = any(m in token for m in ("$", "usd", "us$")) or currency_hint == "USD"

    if any(m in token for m in ("crore", "crores", "cr", "cr.")):
        return "INR crore"
    if any(m in token for m in ("billion", "bn")):
        return "USD billion" if has_usd else ("INR billion" if has_inr else "billion")
    if any(m in token for m in ("million", "mn")):
        return "USD million" if has_usd else ("INR million" if has_inr else "million")

    if has_usd and default_unit and "USD" in default_unit:
        return default_unit
    if has_inr and default_unit and "INR" in default_unit:
        return default_unit
    return default_unit


def detect_growth_basis(text: str) -> GrowthBasis:
    """Distinguish YoY vs QoQ/sequential commentary explicitly."""
    lower = text.lower()
    has_yoy = bool(
        re.search(r"\b(yoy|y-o-y|year-on-year|year\s+over\s+year|annual)\b", lower)
    )
    has_qoq = bool(
        re.search(
            r"\b(qoq|q-o-q|quarter-on-quarter|quarter\s+over\s+quarter|sequential(?:ly)?)\b",
            lower,
        )
    )
    if has_yoy and not has_qoq:
        return "yoy"
    if has_qoq and not has_yoy:
        return "qoq"
    return "unknown"


def _apply_directional_sign(value: float, context: str) -> float:
    """Apply negative sign if context indicates decline/contraction and value is positive."""
    if value < 0:
        return value
    lower = context.lower()
    if re.search(
        r"\b(down|decline[sd]?|decrease[sd]?|drop(?:ped)?|contract(?:ed|ion)|fell|lower\s+by|narrowed)\b",
        lower,
    ):
        return -value
    return value


def _parse_numeric_candidates(
    text: str,
    currency_hint: str | None,
    default_unit: str | None,
    metric_kind: str,
) -> list[tuple[float, str | None, str]]:
    """Return list of (value, normalized_unit, matched_span) found in text."""
    results: list[tuple[float, str | None, str]] = []
    for match in _NUMBER_TOKEN_RE.finditer(text):
        num_str = match.group("num").replace(",", "")
        try:
            val = float(num_str)
        except ValueError:
            continue

        if match.group("paren") or match.group("sign") == "-":
            val = -abs(val)

        prefix = (match.group("prefix") or "").strip()
        suffix = (match.group("suffix") or "").strip()
        raw_unit = f"{prefix} {suffix}".strip()

        # Skip pure integer year tokens like 2024 or 2025 unless explicitly carrying currency/unit
        if not raw_unit and 1990 <= abs(val) <= 2100 and "." not in num_str:
            continue

        # Distinguish percentage values from currency amounts
        is_percent = suffix.lower() in {"%", "percent", "per cent"}
        is_bps = suffix.lower() in {"bps", "basis point", "basis points"}
        is_pp = suffix.lower() in {"percentage point", "percentage points", "pp"}

        if metric_kind == "amount" and (is_percent or is_bps or is_pp):
            continue
        if metric_kind == "margin" and not is_percent:
            continue
        if metric_kind in {"growth", "margin_change"} and not (is_percent or is_bps or is_pp):
            continue

        inferred_currency = currency_hint
        if any(tok in prefix.lower() for tok in ("₹", "inr", "rs")):
            inferred_currency = "INR"
        elif any(tok in prefix.lower() for tok in ("$", "usd")):
            inferred_currency = "USD"

        unit = normalize_unit(
            raw_unit=raw_unit,
            currency_hint=inferred_currency,
            default_unit=default_unit,
            metric_kind=metric_kind if not (is_bps or is_pp) else "raw",
        )
        if is_bps:
            unit = "bps"
        elif is_pp:
            unit = "percentage points"

        results.append((val, unit, match.group(0).strip()))
    return results


def _is_plausible_value(spec: _MetricSpec, value: float, unit: str | None) -> bool:
    """Reject clearly implausible extracted values."""
    if spec.kind == "margin":
        return -100.0 <= value <= 100.0 and unit == "%"
    if spec.kind == "growth":
        return -100.0 <= value <= 500.0 and unit == "%"
    if spec.kind == "margin_change":
        if unit == "bps":
            return -5000.0 <= value <= 5000.0
        return -100.0 <= value <= 100.0
    if spec.kind == "eps":
        return -10000.0 <= value <= 10000.0
    # Absolute revenue / profit / TCV
    return abs(value) > 0


_LEADING_QUARTER_PREFIX_RE = re.compile(
    r"^(?:•\s*)?(?:[1-4]q\s*fy\s*'?(\d{2,4})|q[1-4](?:\s*fy\s*'?(\d{2,4}))?)\s+",
    re.IGNORECASE,
)


def _extract_label_segment(line_lower: str) -> str:
    """Return the label prefix of a line (before ':' / ' at <num>' / first numeric token)."""
    cleaned = _LEADING_QUARTER_PREFIX_RE.sub("", line_lower.strip())
    if ":" in cleaned:
        return cleaned.split(":", 1)[0].strip()
    at_match = re.search(r"\s+at\s+(?:₹|\$|inr|usd|rs\.?|[+-]?\d)", cleaned)
    if at_match:
        prefix = cleaned[: at_match.start()].strip()
        if prefix:
            return prefix
    num_match = re.search(r"(?:₹|\$|inr|usd|rs\.?|\d)", cleaned)
    if num_match:
        prefix = cleaned[: num_match.start()].strip()
        if prefix:
            return prefix
    return cleaned


def _line_matches_alias(line_lower: str, spec: _MetricSpec) -> str | None:
    """Return the longest matching alias if not blocked by excluded phrases in the label."""
    label_segment = _extract_label_segment(line_lower)
    matched_alias: str | None = None
    for alias in sorted(spec.aliases, key=len, reverse=True):
        pattern = rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])"
        if re.search(pattern, label_segment):
            matched_alias = alias
            break

    if not matched_alias:
        return None

    for excluded in spec.excluded_phrases:
        if excluded in label_segment and excluded not in matched_alias:
            return None

    return matched_alias


def _period_date_tokens(period_end_date: str | None) -> tuple[str, ...]:
    """Return formatted month/day/year substrings matching table headers."""
    if not period_end_date:
        return ()
    parts = period_end_date.split("-")
    if len(parts) != 3:
        return ()
    year, month_s, day_s = parts
    day = str(int(day_s))
    months = {
        "03": ("mar", "march"),
        "06": ("jun", "june"),
        "09": ("sep", "september"),
        "12": ("dec", "december"),
    }.get(month_s, ())
    tokens: list[str] = []
    for m in months:
        tokens.append(f"{m}{day},{year}")
        tokens.append(f"{day}{m},{year}")
    return tuple(tokens)


def _is_header_row(row: list[str]) -> bool:
    """Return True when a row looks like a column header rather than metric values."""
    joined = " ".join(row).lower()
    if any(
        tok in joined
        for tok in ("ended", "quarter", "three-month", "three month", "particulars", "fy2", "fy1")
    ):
        return True
    # Purely numeric metric rows typically contain comma-formatted numbers or decimals
    return not bool(re.search(r"\b\d{1,3}(?:,\d{3})+\b|\b\d+\.\d+\b", joined))


def _merged_table_headers(table: list[list[str]]) -> tuple[list[str], int]:
    """Merge multi-line header rows into per-column header strings and return data start row."""
    max_cols = max(len(r) for r in table)
    header_rows: list[list[str]] = [table[0]]
    data_start = 1
    if len(table) > 2 and _is_header_row(table[1]):
        header_rows.append(table[1])
        data_start = 2

    merged: list[str] = []
    for col_i in range(max_cols):
        parts = [
            hr[col_i].strip()
            for hr in header_rows
            if col_i < len(hr) and hr[col_i].strip()
        ]
        merged.append(" ".join(parts))
    return merged, data_start


def _select_table_column_index(
    table: list[list[str]],
    document: ProcessedFinancialDocument,
) -> tuple[int | None, int]:
    """Identify the column index matching the document's primary quarter and data start row.

    Returns (None, data_start) when a table clearly represents full-year results rather than
    quarterly results while the document is a quarterly report.
    """
    header, data_start = _merged_table_headers(table)
    header_joined = " ".join(header).lower()
    is_annual_table = (
        ("year ended" in header_joined or "yearended" in header_joined.replace(" ", ""))
        and "quarter" not in header_joined
        and "three-month" not in header_joined
        and "three month" not in header_joined
    )
    if is_annual_table and document.detected_period and document.detected_period.quarter_number:
        return None, data_start

    if document.detected_period:
        date_tokens = _period_date_tokens(document.detected_period.period_end_date)
        if date_tokens:
            for idx in range(len(header) - 1, 0, -1):
                cell_norm = header[idx].lower().replace(" ", "")
                if any(tok in cell_norm for tok in date_tokens):
                    return idx, data_start

        if document.detected_period.fiscal_quarter:
            fq = document.detected_period.fiscal_quarter.lower().replace(" ", "")
            for idx, cell in enumerate(header[1:], start=1):
                cell_norm = cell.lower().replace(" ", "")
                if fq in cell_norm:
                    return idx, data_start
    return 1, data_start


def _extract_from_tables(
    spec: _MetricSpec,
    document: ProcessedFinancialDocument,
    preferred_basis: Literal["yoy", "qoq", "any"],
) -> ExtractedMetric | None:
    """Layer 1: deterministic table row extraction."""
    candidates: list[ExtractedMetric] = []
    for page in document.pages:
        page_currency, page_unit = _detect_inline_unit(page.text[:2500])
        for table in page.tables:
            if len(table) < 2:
                continue
            col_idx, data_start = _select_table_column_index(table, document)
            if col_idx is None:
                continue
            header_text = " | ".join(table[0])
            table_currency, table_unit = _detect_inline_unit(header_text)
            currency_hint = table_currency or page_currency or document.detected_currency
            default_unit = table_unit or page_unit or document.detected_unit

            for row in table[data_start:]:
                if not row:
                    continue
                label_cell = next((cell.strip() for cell in row if cell.strip()), "")
                if not label_cell:
                    continue
                matched_alias = _line_matches_alias(label_cell.lower(), spec)
                if not matched_alias:
                    continue

                row_text = " | ".join(c for c in row if c.strip())
                if col_idx >= len(row):
                    continue
                target_cell = row[col_idx].strip()
                if not target_cell:
                    continue
                parsed = _parse_numeric_candidates(
                    target_cell,
                    currency_hint=currency_hint,
                    default_unit=default_unit,
                    metric_kind=spec.kind,
                )
                if not parsed:
                    continue

                value, unit, _ = parsed[0]
                if spec.kind in {"growth", "margin_change"}:
                    value = _apply_directional_sign(value, row_text)

                if not _is_plausible_value(spec, value, unit):
                    continue

                basis: GrowthBasis | None = None
                if spec.kind in {"growth", "margin_change"}:
                    basis = detect_growth_basis(f"{header_text} {row_text}")
                    if preferred_basis != "any" and basis not in {preferred_basis, "unknown"}:
                        continue

                candidates.append(
                    ExtractedMetric(
                        metric_name=spec.canonical_name,
                        display_label=label_cell or matched_alias,
                        status="extracted",
                        value=value,
                        unit=unit,
                        growth_basis=basis,
                        period=document.detected_period,
                        source_document=document.source_filename,
                        source_page=page.page_number,
                        evidence=row_text,
                        confidence=0.95,
                        extraction_method="deterministic_table",
                    )
                )

    if not candidates:
        return None
    # Prefer INR crore tables (e.g. Ind AS) over INR million tables when both exist
    candidates.sort(key=lambda c: (c.unit == "INR crore", c.confidence), reverse=True)
    return candidates[0]


def _detect_inline_unit(text: str) -> tuple[str | None, str | None]:
    lower = text.lower()
    if re.search(r"(?:₹|inr|rs\.?)\s*(?:in\s+)?crores?|in\s+(?:₹|inr)\s*crores?", lower):
        return "INR", "INR crore"
    if re.search(r"(?:us\$|usd|\$)\s*(?:in\s+)?millions?|in\s+millions?\s+of\s+(?:us\$|usd|\$)", lower):
        return "USD", "USD million"
    if re.search(r"(?:₹|inr|rs\.?)\s*(?:in\s+)?millions?|in\s+millions?\s+of\s+(?:₹|inr|rs\.?)", lower):
        return "INR", "INR million"
    return None, None


def _extract_inline_growth_or_margin_change(
    spec: _MetricSpec,
    document: ProcessedFinancialDocument,
    preferred_basis: Literal["yoy", "qoq", "any"],
) -> list[ExtractedMetric]:
    """Handle narrative lines where growth/margin change is stated alongside the base metric.

    Example: 'Revenue from Operations at INR 63,973 crore, up 5.6% YoY and 1.2% QoQ'
    Example: 'Operating Margin at 24.5%, expansion of 40 bps QoQ'
    """
    candidates: list[ExtractedMetric] = []
    if spec.canonical_name == "revenue_growth":
        anchor_re = re.compile(r"\b(total\s+revenue|revenue\s+from\s+operations|revenue)\b", re.IGNORECASE)
        block_re = re.compile(r"\b(other\s+income|net\s+profit|profit\s+after\s+tax|margin|annualized|ai\s+revenue|fy\s*\d{2,4})\b", re.IGNORECASE)
    elif spec.canonical_name == "net_profit_growth":
        anchor_re = re.compile(r"\b(net\s+profit|net\s+income|profit\s+for\s+the\s+period|profit\s+after\s+tax|\bpat\b)\b", re.IGNORECASE)
        block_re = re.compile(r"\b(before\s+tax|revenue|operating\s+margin|net\s+cash|fy\s*\d{2,4})\b", re.IGNORECASE)
    elif spec.canonical_name == "operating_margin_change":
        anchor_re = re.compile(r"\b(operating\s+margin|ebit\s+margin|operating\s+profit\s+margin)\b", re.IGNORECASE)
        block_re = re.compile(r"\b(net\s+margin|gross\s+margin|fy\s*\d{2,4})\b", re.IGNORECASE)
    else:
        return candidates

    clause_re = re.compile(
        r"(?P<ctx>(?:up|down|grew|growth|declined?|decreased?|increased?|expansion(?:\s+of)?|contraction(?:\s+of)?|by|of|[+-])?\s*"
        r"[+-]?\d+(?:\.\d+)?\s*(?:%|percent|per\s+cent|bps|basis\s+points|percentage\s+points|pp)"
        r"(?:\s*(?:yoy|y-o-y|year-on-year|qoq|q-o-q|quarter-on-quarter|sequential(?:ly)?))?)",
        re.IGNORECASE,
    )
    change_indicator_re = re.compile(
        r"(?:[+-]\s*\d|\b(?:up|down|grew|growth|declined?|decreased?|increased?|expansion|contraction|yoy|y-o-y|year-on-year|qoq|q-o-q|quarter-on-quarter|sequential(?:ly)?|bps|basis\s+points|percentage\s+points|pp)\b)",
        re.IGNORECASE,
    )

    for page in document.pages:
        lines = page.text.splitlines()
        for idx, line in enumerate(lines):
            stripped = line.strip()
            if not stripped or not anchor_re.search(stripped) or block_re.search(stripped):
                continue

            next_line = lines[idx + 1].strip() if idx + 1 < len(lines) else ""
            clause_matches = list(clause_re.finditer(stripped))
            for m_idx, m in enumerate(clause_matches):
                clause = m.group("ctx").strip()
                if not change_indicator_re.search(clause):
                    continue
                parsed = _parse_numeric_candidates(
                    clause,
                    currency_hint=document.detected_currency,
                    default_unit=document.detected_unit,
                    metric_kind=spec.kind,
                )
                if not parsed:
                    continue
                val, unit, _ = parsed[0]
                val = _apply_directional_sign(val, clause)
                if not _is_plausible_value(spec, val, unit):
                    continue

                basis = detect_growth_basis(clause)
                if basis == "unknown" and next_line and m_idx == len(clause_matches) - 1:
                    basis = detect_growth_basis(next_line[:25])
                if basis == "unknown" and len(clause_matches) == 1:
                    basis = detect_growth_basis(stripped)

                if preferred_basis != "any" and basis not in {preferred_basis, "unknown"}:
                    continue

                confidence = 0.85 if basis != "unknown" else 0.65
                status: Literal["extracted", "uncertain"] = (
                    "extracted" if basis != "unknown" else "uncertain"
                )
                notes = (
                    None
                    if basis != "unknown"
                    else "Growth/change basis (YoY vs QoQ) not explicitly stated in line."
                )

                candidates.append(
                    ExtractedMetric(
                        metric_name=spec.canonical_name,
                        display_label=spec.canonical_name.replace("_", " ").title(),
                        status=status,
                        value=val,
                        unit=unit,
                        growth_basis=basis,
                        period=document.detected_period,
                        source_document=document.source_filename,
                        source_page=page.page_number,
                        evidence=stripped,
                        confidence=confidence,
                        extraction_method="deterministic_pattern",
                        notes=notes,
                    )
                )
    return candidates


def _extract_from_lines(
    spec: _MetricSpec,
    document: ProcessedFinancialDocument,
    preferred_basis: Literal["yoy", "qoq", "any"],
) -> ExtractedMetric | None:
    """Layer 2: deterministic line/pattern extraction across normalized pages."""
    candidates: list[ExtractedMetric] = []

    for page in document.pages:
        lines = page.text.splitlines()
        for idx, line in enumerate(lines):
            stripped = line.strip()
            if not stripped:
                continue

            matched_alias = _line_matches_alias(stripped.lower(), spec)
            if not matched_alias:
                continue

            # Parse numbers only after the matched metric label so prefixes like
            # '4QFY26 Revenue ...' or 'Q2 Revenue ...' are never mistaken for values.
            alias_match = re.search(
                rf"(?<![a-z0-9]){re.escape(matched_alias)}(?![a-z0-9])",
                stripped,
                re.IGNORECASE,
            )
            value_segment = stripped[alias_match.end() :] if alias_match else stripped

            # Look at same line first; if no number on label-only line, inspect next line
            search_window = stripped
            parsed = _parse_numeric_candidates(
                value_segment,
                currency_hint=document.detected_currency,
                default_unit=document.detected_unit,
                metric_kind=spec.kind,
            )
            if not parsed and idx + 1 < len(lines):
                next_line = lines[idx + 1].strip()
                if next_line:
                    search_window = f"{stripped} {next_line}"
                    parsed = _parse_numeric_candidates(
                        next_line,
                        currency_hint=document.detected_currency,
                        default_unit=document.detected_unit,
                        metric_kind=spec.kind,
                    )

            if not parsed:
                continue

            value, unit, _ = parsed[0]
            if spec.kind in {"growth", "margin_change"}:
                value = _apply_directional_sign(value, search_window)

            if not _is_plausible_value(spec, value, unit):
                continue

            basis: GrowthBasis | None = None
            status: Literal["extracted", "uncertain"] = "extracted"
            confidence = 0.9
            notes: str | None = None

            if spec.kind in {"growth", "margin_change"}:
                basis = detect_growth_basis(search_window)
                if preferred_basis != "any" and basis not in {preferred_basis, "unknown"}:
                    continue
                if basis == "unknown":
                    status = "uncertain"
                    confidence = 0.65
                    notes = "Growth/change basis (YoY vs QoQ) not explicitly specified."

            if spec.kind == "amount" and unit is None:
                status = "uncertain"
                confidence = 0.65
                notes = "Currency/scale unit could not be conclusively identified."

            candidates.append(
                ExtractedMetric(
                    metric_name=spec.canonical_name,
                    display_label=matched_alias.title(),
                    status=status,
                    value=value,
                    unit=unit,
                    growth_basis=basis,
                    period=document.detected_period,
                    source_document=document.source_filename,
                    source_page=page.page_number,
                    evidence=search_window,
                    confidence=confidence,
                    extraction_method="deterministic_pattern",
                    notes=notes,
                )
            )

    if not candidates and spec.kind in {"growth", "margin_change"}:
        candidates = _extract_inline_growth_or_margin_change(
            spec, document, preferred_basis
        )

    if not candidates:
        return None

    # Prefer higher confidence, and for growth/margin_change prefer explicit basis
    candidates.sort(
        key=lambda c: (
            c.status == "extracted",
            c.growth_basis == preferred_basis if preferred_basis != "any" else c.growth_basis == "yoy",
            c.confidence,
        ),
        reverse=True,
    )
    return candidates[0]


def _validate_llm_candidate(
    candidate: ExtractedMetric | None,
    document: ProcessedFinancialDocument,
) -> ExtractedMetric | None:
    """Verify any LLM-assisted extraction against verbatim document text."""
    if candidate is None or candidate.value is None or not candidate.evidence:
        return None

    if candidate.evidence not in document.full_text:
        return None

    # Check that numeric representation appears in the cited evidence
    val_str_plain = f"{candidate.value:g}"
    val_str_int = str(int(candidate.value)) if candidate.value.is_integer() else val_str_plain
    normalized_evidence = candidate.evidence.replace(",", "")
    if val_str_plain not in normalized_evidence and val_str_int not in normalized_evidence:
        return None

    return candidate


def extract_metrics_from_document(
    document: ProcessedFinancialDocument,
    requested_metrics: list[str] | None = None,
    growth_basis: Literal["yoy", "qoq", "any"] = "any",
    llm_extractor: OptionalLLMExtractor | None = None,
) -> QuarterFinancialReport:
    """Extract requested financial metrics from a processed document."""
    metric_names = list(requested_metrics or CORE_FINANCIAL_METRICS)
    extracted: dict[str, ExtractedMetric] = {}
    missing: list[str] = []
    warnings: list[str] = []

    if document.detected_period is None:
        warnings.append(
            f"Reporting quarter could not be conclusively identified for '{document.source_filename}'."
        )

    for metric_name in metric_names:
        spec = _METRIC_SPECS.get(metric_name)
        if spec is None:
            missing.append(metric_name)
            extracted[metric_name] = ExtractedMetric(
                metric_name=metric_name,
                status="unavailable",
                value=None,
                period=document.detected_period,
                source_document=document.source_filename,
                confidence=0.0,
                extraction_method="none",
                notes=f"Unsupported metric '{metric_name}'.",
            )
            continue

        result = _extract_from_tables(spec, document, growth_basis)
        if result is None:
            result = _extract_from_lines(spec, document, growth_basis)

        if result is None and llm_extractor is not None:
            llm_candidate = llm_extractor.extract_metric(metric_name, document)
            result = _validate_llm_candidate(llm_candidate, document)
            if llm_candidate is not None and result is None:
                warnings.append(
                    f"Rejected ungrounded LLM extraction for '{metric_name}' in '{document.source_filename}'."
                )

        if result is None:
            missing.append(metric_name)
            extracted[metric_name] = ExtractedMetric(
                metric_name=metric_name,
                status="unavailable",
                value=None,
                period=document.detected_period,
                source_document=document.source_filename,
                confidence=0.0,
                extraction_method="none",
                notes="Metric not reliably found in source document.",
            )
        else:
            extracted[metric_name] = result
            if result.status == "uncertain" and result.notes:
                warnings.append(f"{metric_name}: {result.notes}")

    return QuarterFinancialReport(
        company="TCS",
        period=document.detected_period,
        source_document=document.source_filename,
        metrics=extracted,
        missing_metrics=missing,
        warnings=warnings,
    )
