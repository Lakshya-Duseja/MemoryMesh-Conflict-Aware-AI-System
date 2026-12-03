"""Confidence & provenance scoring engine for MemoryMesh."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Optional

from memorymesh.models import (
    ConfidenceBreakdown,
    MemoryNode,
    MemoryStatus,
    ProvenanceRecord,
    SOURCE_RELIABILITY_DEFAULTS,
    SourceType,
    VerificationStatus,
    _ensure_utc,
)

_VERIFIED_SOURCES = {
    SourceType.ADMIN_OVERRIDE,
    SourceType.OFFICIAL_OPS_LOG,
    SourceType.CI_CD_PIPELINE,
    SourceType.DOCUMENTATION,
    SourceType.AUTOMATED_SENSOR,
}


def resolve_source_reliability(
    source_type: SourceType,
    explicit_reliability: Optional[float] = None,
) -> float:
    """Return reliability in [0, 1] using explicit override or source-type tier default."""
    if explicit_reliability is not None:
        return max(0.0, min(1.0, float(explicit_reliability)))
    return SOURCE_RELIABILITY_DEFAULTS.get(source_type, 0.70)


def derive_verification_status(
    provenance: list[ProvenanceRecord],
    status: MemoryStatus,
) -> VerificationStatus:
    """Derive transparent verification status from source types, corroboration, and lifecycle state."""
    if status == MemoryStatus.REJECTED:
        return VerificationStatus.REJECTED
    if status == MemoryStatus.DISPUTED:
        return VerificationStatus.DISPUTED
    if status == MemoryStatus.PENDING_VERIFICATION:
        return VerificationStatus.PENDING_VERIFICATION

    distinct_sources = {p.source_id for p in provenance}
    has_authoritative = any(p.source_type in _VERIFIED_SOURCES for p in provenance)
    if len(distinct_sources) >= 2 and (has_authoritative or max(p.reliability for p in provenance) >= 0.70):
        return VerificationStatus.CORROBORATED
    if has_authoritative:
        return VerificationStatus.VERIFIED
    return VerificationStatus.UNVERIFIED


def compute_confidence(
    provenance: list[ProvenanceRecord],
    status: MemoryStatus = MemoryStatus.CURRENT,
    valid_from: Optional[datetime] = None,
    reference_time: Optional[datetime] = None,
    active_contradictions: int = 0,
    half_life_days: float = 365.0,
) -> tuple[ConfidenceBreakdown, VerificationStatus]:
    """Compute an explainable confidence score from provenance, verification, corroboration, recency, and conflicts."""
    verification_status = derive_verification_status(provenance, status)
    if not provenance:
        return (
            ConfidenceBreakdown(
                source_reliability=0.5,
                verification_bonus=0.0,
                corroboration_bonus=0.0,
                recency_factor=1.0,
                contradiction_penalty=0.0,
                final_score=0.5,
            ),
            verification_status,
        )

    reliabilities = sorted((p.reliability for p in provenance), reverse=True)
    primary_rel = reliabilities[0]
    distinct_sources = {p.source_id for p in provenance}
    has_evidence = any(bool(p.evidence and p.evidence.strip()) for p in provenance)
    corroboration_count = max(0, len(distinct_sources) - 1)
    corroboration_bonus = min(0.18, 0.07 * corroboration_count)

    verification_bonus_map = {
        VerificationStatus.CORROBORATED: 0.06,
        VerificationStatus.VERIFIED: 0.03 if has_evidence else 0.0,
        VerificationStatus.UNVERIFIED: -0.04,
        VerificationStatus.PENDING_VERIFICATION: -0.05,
        VerificationStatus.DISPUTED: -0.05,
        VerificationStatus.REJECTED: -0.10,
    }
    verification_bonus = verification_bonus_map.get(verification_status, 0.0)

    recency_factor = 1.0
    if valid_from is not None:
        now = _ensure_utc(reference_time or datetime.now(timezone.utc))
        age_days = max(0.0, (now - _ensure_utc(valid_from)).total_seconds() / 86400.0)
        if age_days > 30.0:
            decay = math.exp(-0.15 * ((age_days - 30.0) / half_life_days))
            recency_factor = max(0.78, round(decay, 4))

    contradiction_penalty = min(0.40, 0.18 * active_contradictions)
    if status in (MemoryStatus.DISPUTED, MemoryStatus.PENDING_VERIFICATION) and contradiction_penalty == 0.0:
        contradiction_penalty = 0.15
    elif status == MemoryStatus.REJECTED:
        contradiction_penalty = max(contradiction_penalty, 0.45)

    raw_score = (
        (primary_rel + verification_bonus + corroboration_bonus) * recency_factor
        - contradiction_penalty
    )
    # Single-source claims without external evidence cannot reach near-certainty (99%)
    max_cap = 0.86 if (len(distinct_sources) == 1 and not has_evidence and status != MemoryStatus.REJECTED) else 0.99
    final_score = round(max(0.05, min(max_cap, raw_score)), 4)

    breakdown = ConfidenceBreakdown(
        source_reliability=round(primary_rel, 4),
        verification_bonus=round(verification_bonus, 4),
        corroboration_bonus=round(corroboration_bonus, 4),
        recency_factor=round(recency_factor, 4),
        contradiction_penalty=round(contradiction_penalty, 4),
        final_score=final_score,
    )
    return breakdown, verification_status


def update_memory_confidence(
    memory: MemoryNode,
    active_contradictions: int = 0,
    reference_time: Optional[datetime] = None,
) -> MemoryNode:
    """Recalculate and attach confidence, breakdown, and verification status on a MemoryNode."""
    breakdown, ver_status = compute_confidence(
        provenance=memory.provenance,
        status=memory.status,
        valid_from=memory.temporal.valid_from,
        reference_time=reference_time,
        active_contradictions=active_contradictions,
    )
    memory.confidence = breakdown.final_score
    memory.confidence_breakdown = breakdown
    memory.verification_status = ver_status
    return memory
