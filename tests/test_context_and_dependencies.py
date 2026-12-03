"""Tests for context isolation, non-conflicting tech attributes, and dependency propagation."""

from datetime import datetime, timezone

from memorymesh import DecisionAction, EdgeType, MemoryMesh, MemoryStatus, SourceType


def utc(y: int, m: int, d: int) -> datetime:
    return datetime(y, m, d, 12, 0, tzinfo=timezone.utc)


def test_disjoint_contexts_coexist_and_retrieve_independently():
    mesh = MemoryMesh()

    r_stg = mesh.ingest(
        "AuthService rate limit is 100 req/min in staging.",
        source_id="ops:stg",
        source_type=SourceType.OFFICIAL_OPS_LOG,
        valid_from=utc(2026, 3, 1),
    )
    r_prod = mesh.ingest(
        "AuthService rate limit is 5000 req/min in production.",
        source_id="ops:prod",
        source_type=SourceType.OFFICIAL_OPS_LOG,
        valid_from=utc(2026, 3, 1),
    )

    assert r_stg.action == DecisionAction.ADD
    assert r_prod.action == DecisionAction.COEXIST
    assert r_stg.memory.status == MemoryStatus.CURRENT
    assert r_prod.memory.status == MemoryStatus.CURRENT

    stg_res = mesh.query("AuthService rate limit", context={"environment": "staging"})
    assert len(stg_res.results) == 1
    assert "100 req/min" in stg_res.results[0].memory.content

    prod_res = mesh.query("AuthService rate limit", context={"environment": "production"})
    assert len(prod_res.results) == 1
    assert "5000 req/min" in prod_res.results[0].memory.content


def test_distinct_technologies_on_same_server_do_not_conflict():
    mesh = MemoryMesh()
    r1 = mesh.ingest("Server A uses Python 3.10.", source_type=SourceType.CI_CD_PIPELINE)
    r2 = mesh.ingest("Server A uses PostgreSQL 15.", source_type=SourceType.OFFICIAL_OPS_LOG)

    assert r1.action == DecisionAction.ADD
    assert r2.action == DecisionAction.ADD
    assert len(mesh.list_memories(status=MemoryStatus.CURRENT)) == 2


def test_dependency_impact_propagation_on_replace():
    mesh = MemoryMesh()
    r_py = mesh.ingest(
        "Server A uses Python 3.10.",
        source_id="ci:1",
        source_type=SourceType.CI_CD_PIPELINE,
        valid_from=utc(2025, 1, 15),
    )
    r_dep = mesh.ingest(
        "BillingService depends on Server A running Python 3.10.",
        source_id="docs:arch",
        source_type=SourceType.DOCUMENTATION,
        valid_from=utc(2025, 2, 1),
        depends_on=[r_py.memory.id],
    )
    assert r_dep.memory.needs_review is False

    r_mig = mesh.ingest(
        "Server A migrated to Python 3.12.",
        source_id="ci:2",
        source_type=SourceType.CI_CD_PIPELINE,
        valid_from=utc(2026, 6, 1),
    )
    assert r_mig.action == DecisionAction.REPLACE
    assert r_dep.memory.id in r_mig.impacted_dependents

    dep_updated = mesh.get_memory(r_dep.memory.id)
    assert dep_updated is not None
    assert dep_updated.needs_review is True
    assert len(dep_updated.impact_notes) >= 1

    # Verify IMPACTS edge exists in graph
    graph_data = mesh.export_graph(include_entities=False)
    assert any(
        e["source"] == r_mig.memory.id
        and e["target"] == r_dep.memory.id
        and e["relation"] == EdgeType.IMPACTS.value
        for e in graph_data["edges"]
    )
