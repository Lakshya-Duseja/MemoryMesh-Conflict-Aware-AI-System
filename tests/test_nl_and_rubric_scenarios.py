"""Tests for natural-language temporal/context parsing, progressive modifications, compound claims, and verification status."""

from datetime import datetime, timezone

from memorymesh import (
    DecisionAction,
    MemoryIngestRequest,
    MemoryMesh,
    MemoryStatus,
    SourceType,
    VerificationStatus,
)


def test_nl_month_year_ingestion_and_nl_query():
    mesh = MemoryMesh()
    mesh.ingest(
        "Server A uses Python 3.10 since Jan 2025.",
        source_id="docs:server",
        source_type=SourceType.DOCUMENTATION,
    )
    r2 = mesh.ingest(
        "Server A was migrated to Python 3.12 in August 2026.",
        source_id="ops:deploy-log",
        source_type=SourceType.OFFICIAL_OPS_LOG,
    )
    assert r2.action == DecisionAction.REPLACE
    assert r2.memory.temporal.valid_from == datetime(2026, 8, 1, 0, 0, tzinfo=timezone.utc)
    assert r2.memory.verification_status == VerificationStatus.VERIFIED

    # Natural language temporal query without explicit as_of
    march_resp = mesh.query("What version was Server A using in March 2026?")
    assert len(march_resp.results) == 1
    assert "3.10" in march_resp.results[0].memory.content

    current_resp = mesh.query("What version does Server A currently use?")
    assert len(current_resp.results) == 1
    assert "3.12" in current_resp.results[0].memory.content


def test_compound_production_vs_testing_and_nl_context_query():
    mesh = MemoryMesh()
    req = MemoryIngestRequest(
        content="Server A uses Python 3.12 in production, but Python 3.10 in testing.",
        source_id="ops:env-config",
        source_type=SourceType.OFFICIAL_OPS_LOG,
    )
    results = mesh.ingest_compound(req)
    assert len(results) == 2
    assert results[0].action == DecisionAction.ADD
    assert results[1].action == DecisionAction.COEXIST

    prod = mesh.query("What Python version does Server A use in production?")
    assert len(prod.results) == 1
    assert "3.12" in prod.results[0].memory.content

    testing = mesh.query("What Python version does Server A use in testing?")
    assert len(testing.results) == 1
    assert "3.10" in testing.results[0].memory.content


def test_progressive_job_title_modification():
    mesh = MemoryMesh()
    r1 = mesh.ingest(
        "User's job title is Developer.",
        source_id="hr:profile",
        source_type=SourceType.USER_STATEMENT,
        valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
    )
    assert r1.memory.verification_status == VerificationStatus.UNVERIFIED

    r2 = mesh.ingest(
        "User's job title changed from Developer to Senior Developer.",
        source_id="hr:directory",
        source_type=SourceType.OFFICIAL_OPS_LOG,
        valid_from=datetime(2026, 5, 1, tzinfo=timezone.utc),
    )
    assert r2.action == DecisionAction.MODIFY
    assert r2.memory.status == MemoryStatus.CURRENT
    assert r2.memory.verification_status == VerificationStatus.VERIFIED
    assert mesh.get_memory(r1.memory.id).status == MemoryStatus.HISTORICAL


def test_unknown_entity_query_does_not_return_wrong_server():
    mesh = MemoryMesh()
    mesh.ingest(
        "Server A uses Python 3.12.",
        source_id="ops:prod",
        source_type=SourceType.OFFICIAL_OPS_LOG,
    )

    # Asking about Server B must NOT return Server A
    resp = mesh.query("What is the config for Server B?")
    assert resp.results == []
    assert "Server B" in resp.unknown_entities
    assert "Server B" in resp.answer

    # Completely unrelated query with zero relevance also returns empty
    unrelated = mesh.query("What is the office Wi-Fi password?")
    assert unrelated.results == []

    # After teaching Server B, it must ADD cleanly (not conflict with Server A!)
    r_b = mesh.ingest(
        "Server B uses Python 3.11.",
        source_id="ops:prod",
        source_type=SourceType.OFFICIAL_OPS_LOG,
    )
    assert r_b.action == DecisionAction.ADD
    assert r_b.memory.status == MemoryStatus.CURRENT

    after = mesh.query("What is the config for Server B?")
    assert len(after.results) == 1
    assert "Server B" in after.results[0].memory.content
    assert "3.11" in after.results[0].memory.content


def test_user_created_server_b_beats_higher_confidence_server_a():
    from memorymesh.demo import populate_conflict_demo

    mesh = MemoryMesh()
    populate_conflict_demo(mesh)

    # Lower-trust user statement using conversational phrasing
    r_b = mesh.ingest(
        "creating a server B which uses python 3.13",
        source_id="Team Member",
        source_type=SourceType.USER_STATEMENT,
    )
    assert r_b.action == DecisionAction.ADD
    assert r_b.memory.claim.subject == "server b"

    q1 = mesh.query("What Python version does Server B use?")
    assert len(q1.results) >= 1
    assert q1.results[0].memory.id == r_b.memory.id
    assert q1.answer == "Server B uses Python 3.13."

    q2 = mesh.query("config for Server B")
    assert q2.results[0].memory.id == r_b.memory.id
    assert q2.answer == "Server B uses Python 3.13."


def test_false_news_python_317_even_as_admin_is_rejected_and_latest_python_works():
    from memorymesh.demo import populate_conflict_demo

    mesh = MemoryMesh()
    populate_conflict_demo(mesh)

    # Uncorroborated single-source Admin claim without evidence cannot reach 99%
    r_admin_no_ev = mesh.ingest(
        "Server C uses Redis 7.",
        source_id="admin:alice",
        source_type=SourceType.ADMIN_OVERRIDE,
    )
    assert r_admin_no_ev.action == DecisionAction.ADD
    assert r_admin_no_ev.memory.confidence <= 0.86

    # Implausible false-news version claim ("Python 3.17" in 2026) is REJECTED even as Admin Decision
    r_fake = mesh.ingest(
        "Python 3.17 is officially released.",
        source_id="admin:alice",
        source_type=SourceType.ADMIN_OVERRIDE,
    )
    assert r_fake.action == DecisionAction.REJECT
    assert r_fake.memory.status == MemoryStatus.REJECTED
    assert r_fake.memory.confidence < 0.50

    # Asking for the most recent Python version ignores rejected 3.17 & PostgreSQL 15
    q_latest = mesh.query("which is the most recent python version")
    assert len(q_latest.results) >= 1
    assert q_latest.results[0].memory.claim.attribute == "runtime:python"
    assert q_latest.results[0].memory.claim.value == "3.12"
    assert "3.12" in q_latest.answer

    # Adding plausible Server B Python 3.13 makes 3.13 the most recent active Python version
    mesh.ingest(
        "Server B uses Python 3.13.",
        source_id="ops:deploy",
        source_type=SourceType.OFFICIAL_OPS_LOG,
    )
    q_latest_after = mesh.query("which is the most recent python version")
    assert q_latest_after.results[0].memory.claim.value == "3.13"
    assert "3.13" in q_latest_after.answer


def test_universal_tech_stack_generalization():
    mesh = MemoryMesh()
    # Custom / newly added tech stacks normalize to runtime:<tech> and coexist on the same server
    r_k1 = mesh.ingest(
        "Server A uses Kafka 3.7.",
        source_id="ops:kafka",
        source_type=SourceType.OFFICIAL_OPS_LOG,
    )
    r_k2 = mesh.ingest(
        "Server A uses CustomQueue 2.1.",
        source_id="ops:custom",
        source_type=SourceType.OFFICIAL_OPS_LOG,
    )
    assert r_k1.action == DecisionAction.ADD
    assert r_k2.action == DecisionAction.ADD
    assert r_k1.memory.claim.attribute == "runtime:kafka"
    assert r_k2.memory.claim.attribute == "runtime:customqueue"

    # Upgrading Kafka replaces Kafka 3.7 while leaving CustomQueue 2.1 untouched
    r_k3 = mesh.ingest(
        "Server A upgraded to Kafka 3.8.",
        source_id="ops:kafka-up",
        source_type=SourceType.OFFICIAL_OPS_LOG,
    )
    assert r_k3.action == DecisionAction.REPLACE
    assert mesh.get_memory(r_k1.memory.id).status == MemoryStatus.HISTORICAL
    assert mesh.get_memory(r_k2.memory.id).status == MemoryStatus.CURRENT

    # Implausible version claims on other stacks (Node.js 99, CustomQueue 80.0) are also rejected
    r_bad_node = mesh.ingest(
        "Node.js 99.0 is officially released.",
        source_id="admin:alice",
        source_type=SourceType.ADMIN_OVERRIDE,
    )
    r_bad_custom = mesh.ingest(
        "Server A uses CustomQueue 80.0.",
        source_id="admin:alice",
        source_type=SourceType.ADMIN_OVERRIDE,
    )
    assert r_bad_node.action == DecisionAction.REJECT
    assert r_bad_custom.action == DecisionAction.REJECT

    # Latest-version query works for any tech stack (e.g. Kafka)
    q_kafka = mesh.query("which is the most recent kafka version")
    assert len(q_kafka.results) >= 1
    assert q_kafka.results[0].memory.claim.value == "3.8"
    assert "Kafka 3.8" in q_kafka.answer


def test_one_up_than_latest_postgresql_is_rejected():
    from memorymesh.demo import populate_conflict_demo

    mesh = MemoryMesh()
    populate_conflict_demo(mesh)

    # PostgreSQL 19 (latest plausible 2026 release) is accepted
    r_19 = mesh.ingest(
        "Server A upgraded to PostgreSQL 19.",
        source_id="ops:db",
        source_type=SourceType.OFFICIAL_OPS_LOG,
    )
    assert r_19.action == DecisionAction.REPLACE
    assert r_19.memory.status == MemoryStatus.CURRENT

    # One up from latest (PostgreSQL 20 / "postgre SQL 20") is rejected even as Admin Decision
    r_20 = mesh.ingest(
        "postgre SQL 20 is officially released.",
        source_id="admin:alice",
        source_type=SourceType.ADMIN_OVERRIDE,
    )
    assert r_20.action == DecisionAction.REJECT
    assert r_20.memory.status == MemoryStatus.REJECTED
    assert r_20.memory.confidence < 0.50

    # Asking for the most recent PostgreSQL version returns 19, not rejected 20
    q_pg = mesh.query("which is the most recent postgresql version")
    assert len(q_pg.results) >= 1
    assert q_pg.results[0].memory.claim.value == "19"
    assert "PostgreSQL 19" in q_pg.answer
