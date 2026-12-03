"""Automated tests for initial factual ingestion, sequential updates, contradictions, contexts, and decision logging."""

import logging
from datetime import datetime, timezone

from memorymesh import DecisionAction, MemoryMesh, MemoryStatus, SourceType


def utc(y: int, m: int, d: int) -> datetime:
    return datetime(y, m, d, 12, 0, tzinfo=timezone.utc)


def test_initial_factual_memories_are_never_rejected_with_empty_store():
    """Verify first-time memories across diverse stacks, ports, and versions are accepted when no prior memory exists."""
    initial_facts = [
        "Server A uses Python 3.12.",
        "Server A uses Python 3.16.",
        "Server A uses Chrome 131.",
        "Server A uses Node 3000.",
        "Server A uses Redis 6379.",
        "Server A uses React 21.",
        "Server A uses Go 100ms timeout.",
        "Database port is 5432.",
        "Production Server uses PostgreSQL 16.",
        "AuthService rate limit is 500 req/min.",
    ]

    for fact in initial_facts:
        mesh = MemoryMesh()
        res = mesh.ingest(
            fact,
            source_id="user:initial",
            source_type=SourceType.USER_STATEMENT,
        )
        assert res.action == DecisionAction.ADD, f"Blocked initial memory '{fact}': {res.rationale}"
        assert res.memory.status == MemoryStatus.CURRENT, f"Initial memory '{fact}' got status {res.memory.status}"


def test_distinct_entities_with_similar_words_do_not_collide():
    mesh = MemoryMesh()
    r1 = mesh.ingest("Production Server uses Python 3.12.", source_type=SourceType.OFFICIAL_OPS_LOG)
    r2 = mesh.ingest("Production Service uses Python 3.10.", source_type=SourceType.OFFICIAL_OPS_LOG)
    assert r1.action == DecisionAction.ADD
    assert r2.action == DecisionAction.ADD
    assert r1.memory.status == MemoryStatus.CURRENT
    assert r2.memory.status == MemoryStatus.CURRENT


def test_all_five_decision_types_logged_and_behaving_correctly(caplog):
    caplog.set_level(logging.INFO, logger="memorymesh.contradiction")
    mesh = MemoryMesh()

    # 1. ACCEPT (initial fact)
    r_accept = mesh.ingest(
        "Server A uses Python 3.10.",
        source_id="ops:1",
        source_type=SourceType.OFFICIAL_OPS_LOG,
        valid_from=utc(2026, 1, 1),
    )
    assert r_accept.action == DecisionAction.ADD

    # 2. REPLACE (sequential temporal update)
    r_replace = mesh.ingest(
        "Server A migrated to Python 3.12.",
        source_id="ops:2",
        source_type=SourceType.OFFICIAL_OPS_LOG,
        valid_from=utc(2026, 4, 1),
    )
    assert r_replace.action == DecisionAction.REPLACE
    assert mesh.get_memory(r_accept.memory.id).status == MemoryStatus.HISTORICAL

    # 3. MODIFY (corroboration / refinement)
    r_modify = mesh.ingest(
        "Server A uses Python 3.12 with Poetry.",
        source_id="ops:3",
        source_type=SourceType.OFFICIAL_OPS_LOG,
        valid_from=utc(2026, 4, 5),
    )
    assert r_modify.action == DecisionAction.MODIFY

    # 4. COEXIST (different contexts)
    r_coexist = mesh.ingest(
        "Server A uses Python 3.10 in testing.",
        source_id="ops:test",
        source_type=SourceType.OFFICIAL_OPS_LOG,
        valid_from=utc(2026, 4, 6),
    )
    assert r_coexist.action == DecisionAction.COEXIST
    assert r_coexist.memory.status == MemoryStatus.CURRENT

    # 5. REJECT (low-reliability rumor contradicting verified memory)
    r_reject = mesh.ingest(
        "Server A uses Python 3.8.",
        source_id="chat:rumor",
        source_type=SourceType.RUMOR,
        valid_from=utc(2026, 5, 1),
    )
    assert r_reject.action == DecisionAction.REJECT
    assert r_reject.memory.status == MemoryStatus.REJECTED

    log_text = caplog.text
    for expected in ("Decision=ACCEPT", "Decision=REPLACE", "Decision=MODIFY", "Decision=COEXIST", "Decision=REJECT"):
        assert expected in log_text
