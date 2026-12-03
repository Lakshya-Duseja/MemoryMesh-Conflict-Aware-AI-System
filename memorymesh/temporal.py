"""Temporal reasoning engine for MemoryMesh."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Optional

from dateutil import parser as dateutil_parser

from memorymesh.models import MemoryNode, MemoryStatus, TemporalWindow, _ensure_utc


_HISTORICAL_CUES = (
    "used to",
    "previously",
    "formerly",
    "in the past",
    "prior to",
    "deprecated on",
    "retired on",
    "until ",
)

_TRANSITION_CUES = (
    "migrated to",
    "was migrated to",
    "will migrate to",
    "upgraded to",
    "was upgraded to",
    "will upgrade to",
    "will be upgraded to",
    "switched to",
    "will switch to",
    "moved to",
    "will move to",
    "transitioned to",
    "will transition to",
    "replaced with",
    "replaced by",
    "updated to",
    "was updated to",
    "will update to",
    "changed to",
    "will change to",
    "changed from",
    "now uses",
    "is now",
    "are now",
    "scheduled to upgrade to",
    "scheduled to migrate to",
    "planned migration to",
)

_FUTURE_CUES = (
    "will ",
    "will be ",
    "scheduled",
    "planned",
    "plans to",
    "going to ",
    "upcoming",
)

_MONTHS_PATTERN = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)

_MONTHS_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}

_CORRECTION_CUES = (
    "actually",
    "correction",
    "clarif",
    "happened in",
    "took place in",
    "backdated",
    "originally in",
    "effective from",
)


_CURRENT_STATE_CUES = (
    "currently",
    "right now",
    "at the moment",
    "presently",
    "today",
    "still uses",
    "still runs",
)

_EARLIER_PERIOD_CUES = (
    "since ",
    "from ",
    "in ",
    "during ",
    "between ",
    "until ",
    "before ",
    "used to",
    "previously",
    "formerly",
    "originally",
    "prior to",
)


def parse_temporal_cues(
    text: str,
    explicit_valid_from: Optional[datetime] = None,
    explicit_valid_to: Optional[datetime] = None,
    reference_time: Optional[datetime] = None,
) -> TemporalWindow:
    """Extract temporal bounds and historical/transition cues from text and explicit fields."""
    now = _ensure_utc(reference_time or datetime.now(timezone.utc))
    lower = text.lower()

    valid_from = _ensure_utc(explicit_valid_from) if explicit_valid_from else None
    valid_to = _ensure_utc(explicit_valid_to) if explicit_valid_to else None
    expr_parts: list[str] = []
    has_explicit_date = explicit_valid_from is not None

    is_historical = any(cue in lower for cue in _HISTORICAL_CUES)
    is_current = any(cue in lower for cue in _CURRENT_STATE_CUES)

    # Match "until/before <ISO or Month D, YYYY or Month YYYY>"
    until_match = re.search(
        rf"\b(?:until|before|ended on|deprecated on)\s+"
        rf"(\d{{4}}-\d{{2}}-\d{{2}}(?:[T\s]\d{{2}}:\d{{2}}(?::\d{{2}})?Z?)?"
        rf"|{_MONTHS_PATTERN}\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+20\d{{2}}"
        rf"|{_MONTHS_PATTERN}\s+20\d{{2}})\b",
        text,
        flags=re.IGNORECASE,
    )
    if until_match:
        parsed_to = _safe_parse_dt(until_match.group(1))
        if parsed_to and valid_to is None:
            valid_to = parsed_to
            expr_parts.append(f"until {until_match.group(1)}")
            is_historical = True

    # Match "since/as of/from/on/by/for <ISO>"
    since_iso = re.search(
        r"\b(?:since|as of|starting|effective|from|on|by|for)\s+(\d{4}-\d{2}-\d{2}(?:[T\s]\d{2}:\d{2}(?::\d{2})?Z?)?)",
        text,
        flags=re.IGNORECASE,
    )
    if since_iso:
        parsed_from = _safe_parse_dt(since_iso.group(1))
        if parsed_from and valid_from is None:
            valid_from = parsed_from
            expr_parts.append(since_iso.group(0).strip())
            has_explicit_date = True

    # Match "<Month D, YYYY>" (e.g., "since June 1, 2026", "by March 15, 2027")
    if valid_from is None:
        month_day_yr = re.search(
            rf"\b(?:since|as of|starting|effective|from|on|in|by|for)?\s*({_MONTHS_PATTERN}\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+20\d{{2}})\b",
            text,
            flags=re.IGNORECASE,
        )
        if month_day_yr:
            parsed_mdy = _safe_parse_dt(month_day_yr.group(1))
            if parsed_mdy:
                valid_from = parsed_mdy
                expr_parts.append(month_day_yr.group(0).strip())
                has_explicit_date = True

    # Match "since/in/by <Month YYYY>" (e.g., "in August 2026", "starting March 2027")
    if valid_from is None:
        month_yr = re.search(
            rf"\b(?:in|since|as of|from|on|by|for|starting|effective)?\s*({_MONTHS_PATTERN}\s+20\d{{2}})\b",
            text,
            flags=re.IGNORECASE,
        )
        if month_yr:
            parsed_my = _safe_parse_dt(month_yr.group(1))
            if parsed_my:
                valid_from = parsed_my.replace(day=1)
                expr_parts.append(month_yr.group(0).strip())
                has_explicit_date = True

    # Match standalone month without year (e.g., "in February", "since March", "January:")
    has_future = has_future_cue(text)
    if valid_from is None:
        month_only = re.search(
            rf"\b(?:in|since|as of|from|during|by|for|starting|effective)\s+({_MONTHS_PATTERN})\b|^\s*({_MONTHS_PATTERN})\s*:",
            text,
            flags=re.IGNORECASE,
        )
        if month_only:
            raw_m = (month_only.group(1) or month_only.group(2)).strip()
            # Guard against lowercase modal verb "may"
            if not (raw_m == "may" and not month_only.group(2)):
                m_num = _MONTHS_MAP.get(raw_m.lower())
                if m_num:
                    target_year = now.year + 1 if (has_future and m_num < now.month) else now.year
                    valid_from = datetime(target_year, m_num, 1, tzinfo=timezone.utc)
                    expr_parts.append(month_only.group(0).strip())
                    has_explicit_date = True

    # Match "in/from/by/starting/effective YYYY" (e.g. "In 2024", "starting 2027")
    if valid_from is None:
        year_match = re.search(r"\b(?:in|from|by|starting|effective|for)\s+(20\d{2})\b", lower)
        if year_match:
            year = int(year_match.group(1))
            valid_from = datetime(year, 1, 1, tzinfo=timezone.utc)
            if is_historical and valid_to is None and year < now.year:
                valid_to = datetime(year + 1, 1, 1, tzinfo=timezone.utc)
            expr_parts.append(year_match.group(0).strip())
            has_explicit_date = True

    # Relative past & future cues
    if valid_from is None:
        if "yesterday" in lower:
            valid_from = now - timedelta(days=1)
            expr_parts.append("yesterday")
            has_explicit_date = True
        elif "last week" in lower:
            valid_from = now - timedelta(days=7)
            expr_parts.append("last week")
            has_explicit_date = True
        elif "last month" in lower:
            valid_from = now - timedelta(days=30)
            expr_parts.append("last month")
            has_explicit_date = True
        elif "tomorrow" in lower:
            valid_from = now + timedelta(days=1)
            expr_parts.append("tomorrow")
            has_explicit_date = True
        elif "next week" in lower:
            valid_from = now + timedelta(days=7)
            expr_parts.append("next week")
            has_explicit_date = True
        elif "next month" in lower:
            valid_from = now + timedelta(days=30)
            expr_parts.append("next month")
            has_explicit_date = True
        elif "next year" in lower:
            valid_from = datetime(now.year + 1, 1, 1, tzinfo=timezone.utc)
            expr_parts.append("next year")
            has_explicit_date = True
        else:
            valid_from = now

    if valid_to is not None and valid_to <= now and not any(cue in lower for cue in _TRANSITION_CUES):
        is_historical = True

    return TemporalWindow(
        valid_from=valid_from,
        valid_to=valid_to,
        temporal_expression=", ".join(expr_parts) if expr_parts else None,
        is_historical_assertion=is_historical,
        is_current_assertion=is_current,
        has_explicit_date=has_explicit_date,
    )


def _safe_parse_dt(raw: str) -> Optional[datetime]:
    try:
        dt = dateutil_parser.parse(raw)
        return _ensure_utc(dt)
    except (ValueError, TypeError):
        return None


def extract_query_as_of(query_text: str) -> Optional[datetime]:
    """Infer a point-in-time `as_of` timestamp from natural-language query cues like 'in March 2026' or 'as of 2025-03-01'."""
    low = query_text.lower()
    now = datetime.now(timezone.utc)

    iso_match = re.search(
        r"\b(?:in|as of|on|at|during|by|for|after)\s+(\d{4}-\d{2}-\d{2}(?:[T\s]\d{2}:\d{2}(?::\d{2})?Z?)?)\b",
        query_text,
        flags=re.IGNORECASE,
    )
    if iso_match:
        parsed = _safe_parse_dt(iso_match.group(1))
        if parsed:
            return parsed

    month_yr = re.search(
        rf"\b(?:in|during|as of|back in|by|for|after)\s+({_MONTHS_PATTERN}\s+20\d{{2}})\b",
        query_text,
        flags=re.IGNORECASE,
    )
    if month_yr:
        parsed = _safe_parse_dt(month_yr.group(1))
        if parsed:
            # Mid-month snapshot cleanly captures facts valid throughout that month
            return parsed.replace(day=15, hour=12, minute=0, second=0)

    year_only = re.search(r"\b(?:in|during|back in|by|for|after)\s+(20\d{2})\b", query_text, flags=re.IGNORECASE)
    if year_only:
        return datetime(int(year_only.group(1)), 6, 15, 12, 0, tzinfo=timezone.utc)

    month_only = re.search(
        rf"\b(?:in|during|as of|back in|by|for)\s+({_MONTHS_PATTERN})\b",
        query_text,
        flags=re.IGNORECASE,
    )
    if month_only:
        raw_m = month_only.group(1).strip()
        if raw_m != "may":
            m_num = _MONTHS_MAP.get(raw_m.lower())
            if m_num:
                ref_year = now.year + 1 if (has_future_cue(query_text) and m_num < now.month) else now.year
                return datetime(ref_year, m_num, 15, 12, 0, tzinfo=timezone.utc)

    if "tomorrow" in low:
        return now + timedelta(days=1)
    if "next week" in low:
        return now + timedelta(days=7)
    if "next month" in low:
        return now + timedelta(days=30)
    if "next year" in low:
        return datetime(now.year + 1, 6, 15, 12, 0, tzinfo=timezone.utc)

    return None


def has_transition_cue(text: str) -> bool:
    lower = text.lower()
    return any(cue in lower for cue in _TRANSITION_CUES)


def has_future_cue(text: str) -> bool:
    lower = text.lower()
    return any(cue in lower for cue in _FUTURE_CUES)


def infer_tense(
    text: str,
    temporal: TemporalWindow,
    explicit_tense: Optional[str] = None,
    is_planned: bool = False,
) -> str:
    """Classify claim tense as 'past', 'present', or 'planned'."""
    if is_planned or (explicit_tense and explicit_tense.strip().lower() == "planned"):
        return "planned"
    if has_future_cue(text):
        return "planned"
    if explicit_tense and explicit_tense.strip().lower() in ("past", "present"):
        return explicit_tense.strip().lower()
    lower = text.lower()
    if temporal.is_historical_assertion or re.search(r"\b(?:was|were|used|migrated|upgraded|deployed|changed|updated)\b", lower):
        return "past"
    return "present"


def is_future_effective(
    temporal: TemporalWindow,
    reference_time: Optional[datetime] = None,
    content: str = "",
) -> bool:
    """Return True if event_time exceeds server reference_time by more than 5 minutes."""
    vf = _ensure_utc(temporal.valid_from)
    ref = _ensure_utc(reference_time or datetime.now(timezone.utc))
    return vf > (ref + timedelta(minutes=5))


def has_correction_cue(text: str) -> bool:
    lower = text.lower()
    return any(cue in lower for cue in _CORRECTION_CUES)


def is_stale_claim(incoming: TemporalWindow, existing: TemporalWindow) -> bool:
    """Return True if the incoming claim strictly predates an already-established truth."""
    inc_from = _ensure_utc(incoming.valid_from)
    ext_from = _ensure_utc(existing.valid_from)
    return inc_from < ext_from


def filter_memories_at(
    memories: list[MemoryNode],
    as_of: Optional[datetime] = None,
    include_historical: bool = False,
    include_disputed: bool = True,
    include_rejected: bool = False,
    include_scheduled: bool = False,
) -> list[MemoryNode]:
    """Return memories valid at `as_of` (or matching lifecycle filters)."""
    target_ts = _ensure_utc(as_of) if as_of else None
    result: list[MemoryNode] = []

    for mem in memories:
        if mem.status == MemoryStatus.REJECTED and not include_rejected:
            continue
        if mem.status in (MemoryStatus.DISPUTED, MemoryStatus.PENDING_VERIFICATION) and not include_disputed:
            continue

        if target_ts is not None:
            # Point-in-time query: inspect historical, current & scheduled memories whose window spans target_ts
            if mem.temporal.is_valid_at(target_ts):
                result.append(mem)
            elif include_historical and mem.status == MemoryStatus.HISTORICAL:
                result.append(mem)
            elif include_scheduled and mem.status == MemoryStatus.SCHEDULED:
                result.append(mem)
        else:
            if mem.status == MemoryStatus.HISTORICAL and not include_historical:
                continue
            if mem.status == MemoryStatus.SCHEDULED and not include_scheduled:
                continue
            result.append(mem)

    return result


def build_timeline(memories: list[MemoryNode], subject: Optional[str] = None) -> list[MemoryNode]:
    """Order memories chronologically for timeline inspection."""
    filtered = memories
    if subject:
        s_norm = subject.strip().lower()
        filtered = [m for m in memories if m.claim.subject == s_norm or s_norm in m.claim.entities]
    return sorted(
        filtered,
        key=lambda m: (_ensure_utc(m.temporal.valid_from), _ensure_utc(m.created_at)),
    )
