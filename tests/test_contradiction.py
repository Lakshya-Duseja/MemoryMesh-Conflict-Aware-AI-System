"""Tests for contradiction resolution: REPLACE, MODIFY, COEXIST, and REJECT."""

from datetime import datetime, timezone

from memorymesh import DecisionAction, MemoryMesh, MemoryStatus, SourceType


def utc(y: int, m: int, d: int) -> datetime:
    return datetime(y, m, d, 12, 0, tzinfo=timezone.utc)


def test_modify_refinement_and_corroboration():
    mesh = MemoryMesh()
    r1 = mesh.ingest(
        "Database backup runs daily.",
        source_id="user:alice",
        source_type=SourceType.USER_STATEMENT,
        valid_from=utc(2026, 1, 1),
    )
    assert r1.action == DecisionAction.ADD
    initial_conf = r1.memory.confidence

    # Refinement adds schedule details and retention
    r2 = mesh.ingest(
        "Database backup runs daily at 02:00 UTC with 30-day retention.",
        source_id="ops:backup-tf",
        source_type=SourceType.OFFICIAL_OPS_LOG,
        valid_from=utc(2026, 1, 5),
    )
    assert r2.action == DecisionAction.MODIFY
    assert r2.memory.status == MemoryStatus.CURRENT
    assert r2.memory.confidence > initial_conf
    assert len(r2.memory.provenance) == 2

    old = mesh.get_memory(r1.memory.id)
    assert old is not None
    assert old.status == MemoryStatus.HISTORICAL
    assert old.modified_by == r2.memory.id

    # Exact corroboration from another source boosts confidence further
    r3 = mesh.ingest(
        "Database backup runs daily at 02:00 UTC with 30-day retention.",
        source_id="ci:backup-check",
        source_type=SourceType.CI_CD_PIPELINE,
        valid_from=utc(2026, 1, 6),
    )
    assert r3.action == DecisionAction.MODIFY
    assert r3.memory.confidence >= r2.memory.confidence
    assert len(r3.memory.provenance) == 3


def test_reject_low_authority_and_stale_claims():
    mesh = MemoryMesh()
    r_auth = mesh.ingest(
        "Server A uses Python 3.12.",
        source_id="ci:prod",
        source_type=SourceType.CI_CD_PIPELINE,
        valid_from=utc(2026, 6, 1),
    )
    assert r_auth.action == DecisionAction.ADD

    # Rumor contradicting verified CI/CD memory -> REJECT
    r_rumor = mesh.ingest(
        "Server A uses Python 3.8.",
        source_id="slack:rumor",
        source_type=SourceType.RUMOR,
        valid_from=utc(2026, 7, 1),
    )
    assert r_rumor.action == DecisionAction.REJECT
    assert r_rumor.memory.status == MemoryStatus.REJECTED
    assert r_rumor.memory.rejected_reason is not None

    # Stale non-historical report with older timestamp -> REJECT
    r_stale = mesh.ingest(
        "Server A uses Python 3.10.",
        source_id="user:old-ticket",
        source_type=SourceType.USER_STATEMENT,
        valid_from=utc(2025, 4, 1),
    )
    assert r_stale.action == DecisionAction.REJECT
    assert r_stale.memory.status == MemoryStatus.REJECTED

    # Current truth untouched
    res = mesh.query("What Python version does Server A use?")
    assert len(res.results) == 1
    assert res.results[0].memory.id == r_auth.memory.id


def test_disputed_coexistence_and_authoritative_resolution():
    mesh = MemoryMesh()
    r1 = mesh.ingest(
        "CacheService TTL is 300 seconds.",
        source_id="api:east",
        source_type=SourceType.THIRD_PARTY_API,
        valid_from=utc(2026, 8, 1),
    )
    r2 = mesh.ingest(
        "CacheService TTL is 60 seconds.",
        source_id="api:west",
        source_type=SourceType.THIRD_PARTY_API,
        valid_from=utc(2026, 8, 1),
    )
    assert r2.action == DecisionAction.COEXIST
    assert r2.memory.status == MemoryStatus.DISPUTED
    assert mesh.get_memory(r1.memory.id).status == MemoryStatus.DISPUTED

    # Query surfaces dispute warning
    q = mesh.query("CacheService TTL")
    assert len(q.results) == 2
    assert any("DISPUTED" in w for w in q.warnings)

    # Admin override resolves both disputed memories
    r3 = mesh.ingest(
        "CacheService TTL is 120 seconds.",
        source_id="admin:sre-lead",
        source_type=SourceType.ADMIN_OVERRIDE,
        valid_from=utc(2026, 8, 2),
    )
    assert r3.action == DecisionAction.REPLACE
    assert mesh.get_memory(r1.memory.id).status == MemoryStatus.HISTORICAL
    assert mesh.get_memory(r2.memory.id).status == MemoryStatus.HISTORICAL
    assert r3.memory.status == MemoryStatus.CURRENT
