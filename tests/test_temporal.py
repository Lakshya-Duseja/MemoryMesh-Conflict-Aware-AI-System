"""Tests for temporal reasoning, point-in-time queries, and timelines."""

from datetime import datetime, timezone

from memorymesh import DecisionAction, MemoryMesh, MemoryStatus, SourceType


def utc(y: int, m: int, d: int) -> datetime:
    return datetime(y, m, d, 12, 0, tzinfo=timezone.utc)


def test_python_migration_example_temporal_validity():
    mesh = MemoryMesh()

    r1 = mesh.ingest(
        "Server A uses Python 3.10.",
        source_id="ci:1",
        source_type=SourceType.CI_CD_PIPELINE,
        valid_from=utc(2025, 1, 15),
    )
    assert r1.action == DecisionAction.ADD
    assert r1.memory.status == MemoryStatus.CURRENT

    r2 = mesh.ingest(
        "Server A migrated to Python 3.12.",
        source_id="ci:2",
        source_type=SourceType.CI_CD_PIPELINE,
        valid_from=utc(2026, 6, 1),
    )
    assert r2.action == DecisionAction.REPLACE
    assert r2.memory.status == MemoryStatus.CURRENT

    old_mem = mesh.get_memory(r1.memory.id)
    assert old_mem is not None
    assert old_mem.status == MemoryStatus.HISTORICAL
    assert old_mem.valid_to if hasattr(old_mem, "valid_to") else old_mem.temporal.valid_to == utc(2026, 6, 1)
    assert old_mem.superseded_by == r2.memory.id

    # Query current -> Python 3.12 only
    current_res = mesh.query("What Python version does Server A use?")
    assert len(current_res.results) == 1
    assert "3.12" in current_res.results[0].memory.content

    # Query point-in-time 2025 -> Python 3.10 only
    hist_res = mesh.query("What Python version does Server A use?", as_of=utc(2025, 3, 1))
    assert len(hist_res.results) == 1
    assert "3.10" in hist_res.results[0].memory.content

    # Timeline preserves chronological order
    tl = mesh.timeline("Server A")
    assert [m.claim.value for m in tl] == ["3.10", "3.12"]


def test_historical_backfill_does_not_overwrite_current_truth():
    mesh = MemoryMesh()
    mesh.ingest(
        "Server A uses Python 3.12.",
        source_id="ci:current",
        source_type=SourceType.CI_CD_PIPELINE,
        valid_from=utc(2026, 6, 1),
    )

    backfill = mesh.ingest(
        "Previously in 2024, Server A used to use Python 3.9.",
        source_id="docs:archive",
        source_type=SourceType.DOCUMENTATION,
        valid_from=utc(2024, 1, 1),
        valid_to=utc(2025, 1, 1),
    )
    assert backfill.memory.status == MemoryStatus.HISTORICAL

    now_res = mesh.query("Server A Python version")
    assert len(now_res.results) == 1
    assert "3.12" in now_res.results[0].memory.content


def test_scenario_a_b_c_d_temporal_reasoning_suite():
    # Scenario A: Normal update (Jan 3.10 -> Mar 3.12)
    mesh = MemoryMesh()
    jan = utc(2026, 1, 1)
    feb = utc(2026, 2, 1)
    mar = utc(2026, 3, 1)
    apr = utc(2026, 4, 1)

    r_jan = mesh.ingest(
        "Server A uses Python 3.10.",
        source_id="ops:inventory",
        source_type=SourceType.OFFICIAL_OPS_LOG,
        valid_from=jan,
        recorded_at=jan,
    )
    # Verify Section 2 metadata properties
    assert r_jan.memory.entity == "server a"
    assert r_jan.memory.attribute == "runtime:python"
    assert r_jan.memory.value == "3.10"
    assert r_jan.memory.source == "ops:inventory"
    assert r_jan.memory.valid_from == jan
    assert r_jan.memory.valid_until is None
    assert r_jan.memory.recorded_at == jan

    r_mar = mesh.ingest(
        "Server A upgraded to Python 3.12.",
        source_id="ops:deploy",
        source_type=SourceType.OFFICIAL_OPS_LOG,
        valid_from=mar,
        recorded_at=mar,
    )
    assert r_mar.action == DecisionAction.REPLACE
    assert mesh.get_memory(r_jan.memory.id).status == MemoryStatus.HISTORICAL
    assert mesh.get_memory(r_jan.memory.id).valid_until == mar
    assert r_mar.memory.status == MemoryStatus.CURRENT
    assert r_mar.memory.valid_until is None

    # Scenario B: Historical correction in April clarifying upgrade happened in February
    r_corr = mesh.ingest(
        "User clarifies that Server A actually upgraded to Python 3.12 in February 2026.",
        source_id="user:alice",
        source_type=SourceType.USER_STATEMENT,
        valid_from=feb,
        recorded_at=apr,
    )
    assert r_corr.action == DecisionAction.MODIFY
    corrected_312 = mesh.get_memory(r_mar.memory.id)
    corrected_310 = mesh.get_memory(r_jan.memory.id)
    assert corrected_312.valid_from == feb  # Corrected to Feb, NOT Apr!
    assert corrected_310.valid_until == feb  # Closed at Feb, NOT Mar!
    assert corrected_312.provenance[-1].recorded_at == apr  # Preserves when correction arrived

    # Point-in-time query in mid-February now reflects Python 3.12!
    feb_res = mesh.query("What Python version did Server A use?", as_of=utc(2026, 2, 15))
    assert len(feb_res.results) == 1
    assert feb_res.results[0].memory.value == "3.12"

    # Scenario C: Contradictory incoming statement without transition cue does NOT blindly overwrite
    r_contra = mesh.ingest(
        "Server A currently uses Python 3.10.",
        source_id="user:bob",
        source_type=SourceType.USER_STATEMENT,
        valid_from=utc(2026, 5, 1),
        recorded_at=utc(2026, 5, 1),
    )
    assert r_contra.action == DecisionAction.COEXIST
    assert r_contra.memory.status == MemoryStatus.PENDING_VERIFICATION
    assert r_contra.memory.needs_review is True
    assert mesh.get_memory(r_mar.memory.id).status == MemoryStatus.CURRENT  # 3.12 preserved!

    # Scenario D: Different contexts ("Production Server" vs "Testing Server") coexist cleanly
    ctx_mesh = MemoryMesh()
    r_prod = ctx_mesh.ingest(
        "Production Server uses Python 3.12.",
        source_id="ops:prod",
        source_type=SourceType.OFFICIAL_OPS_LOG,
    )
    r_test = ctx_mesh.ingest(
        "Testing Server uses Python 3.10.",
        source_id="ops:test",
        source_type=SourceType.OFFICIAL_OPS_LOG,
    )
    assert r_prod.action == DecisionAction.ADD
    assert r_test.action == DecisionAction.COEXIST
    assert r_prod.memory.status == MemoryStatus.CURRENT
    assert r_test.memory.status == MemoryStatus.CURRENT

    q_prod = ctx_mesh.query("What Python version does Server use in production?")
    assert len(q_prod.results) == 1
    assert q_prod.results[0].memory.value == "3.12"

    q_test = ctx_mesh.query("What Python version does Server use in testing?")
    assert len(q_test.results) == 1
    assert q_test.results[0].memory.value == "3.10"


def test_scenario_e_and_section_5_temporal_queries():
    mesh = MemoryMesh()
    # Multiple sequential updates to the same attribute
    mesh.ingest(
        "Server A uses Python 3.10.",
        source_id="ops:1",
        source_type=SourceType.OFFICIAL_OPS_LOG,
        valid_from=utc(2026, 1, 1),
    )
    mesh.ingest(
        "Server A upgraded to Python 3.11.",
        source_id="ops:2",
        source_type=SourceType.OFFICIAL_OPS_LOG,
        valid_from=utc(2026, 2, 15),
    )
    mesh.ingest(
        "Server A upgraded to Python 3.12.",
        source_id="ops:3",
        source_type=SourceType.OFFICIAL_OPS_LOG,
        valid_from=utc(2026, 6, 1),
    )
    mesh.ingest(
        "Server A upgraded to Python 3.13.",
        source_id="ops:4",
        source_type=SourceType.OFFICIAL_OPS_LOG,
        valid_from=utc(2026, 9, 1),
    )

    # Current-state query
    q_cur = mesh.query("What Python version does Server A currently use?")
    assert len(q_cur.results) == 1
    assert q_cur.results[0].memory.value == "3.13"

    # Scenario E: Historical query ("in March" -> 3.11 was active in March 2026)
    q_mar = mesh.query("Which Python version was Server A using in March?")
    assert len(q_mar.results) == 1
    assert q_mar.results[0].memory.value == "3.11"
    assert "historical" in q_mar.answer.lower()

    # Query asking when a particular value changed
    q_when = mesh.query("When did Server A upgrade from Python 3.10?")
    assert "3.10" in q_when.answer
    assert "3.11" in q_when.answer
    assert "Feb 15, 2026" in q_when.answer

    # Query asking for complete history of an entity's attribute
    q_hist = mesh.query("Show me the complete Python version history of Server A.")
    assert [r.memory.value for r in q_hist.results] == ["3.10", "3.11", "3.12", "3.13"]
    assert "[Historical]" in q_hist.answer
    assert "[Current]" in q_hist.answer


def test_duplicate_missing_dates_invalid_range_and_timeline_api(tmp_path):
    import sqlite3
    import pytest
    from fastapi.testclient import TestClient
    from pydantic import ValidationError
    from memorymesh.api import create_app
    from memorymesh.models import MemoryIngestRequest

    mesh = MemoryMesh()

    # Missing dates default gracefully
    r1 = mesh.ingest(
        "Server A uses Python 3.12.",
        source_id="ops:1",
        source_type=SourceType.OFFICIAL_OPS_LOG,
    )
    assert r1.memory.valid_from is not None
    assert r1.memory.valid_until is None
    assert r1.memory.recorded_at is not None

    # Duplicate memory does not create redundant current records
    r_dup = mesh.ingest(
        "Server A uses Python 3.12.",
        source_id="ops:1",
        source_type=SourceType.OFFICIAL_OPS_LOG,
    )
    assert r_dup.action == DecisionAction.MODIFY
    assert len(mesh.list_memories(status=MemoryStatus.CURRENT)) == 1

    # Invalid date range rejected cleanly
    with pytest.raises(ValidationError):
        MemoryIngestRequest(
            content="Server A uses Python 3.11.",
            valid_from=utc(2026, 6, 1),
            valid_to=utc(2026, 1, 1),
        )

    # Backward compatibility: load legacy SQLite row without recorded_at field
    db_file = tmp_path / "legacy.db"
    m_disk = MemoryMesh(db_path=db_file)
    r_saved = m_disk.ingest("Server A uses Python 3.12.", source_type=SourceType.OFFICIAL_OPS_LOG)
    m_disk.close()
    conn = sqlite3.connect(db_file)
    row_json = conn.execute("SELECT payload FROM memories WHERE id = ?", (r_saved.memory.id,)).fetchone()[0]
    import json
    legacy_obj = json.loads(row_json)
    legacy_obj.pop("recorded_at", None)
    conn.execute("UPDATE memories SET payload = ? WHERE id = ?", (json.dumps(legacy_obj), r_saved.memory.id))
    conn.commit()
    conn.close()
    m_reloaded = MemoryMesh(db_path=db_file)
    assert m_reloaded.get_memory(r_saved.memory.id).recorded_at is not None
    m_reloaded.close()

    # FastAPI validation & project-scoped dynamic /timeline filtering
    client = TestClient(create_app())
    signup = client.post(
        "/api/auth/signup",
        json={"name": "Timeline User", "email": "tl@example.com", "password": "secret123"},
    ).json()
    hdrs = {"Authorization": f"Bearer {signup['token']}"}
    pid = client.post(
        "/api/projects",
        headers=hdrs,
        json={"name": "Timeline Test", "description": ""},
    ).json()["id"]

    client.post(
        f"/api/projects/{pid}/memories/ingest",
        headers=hdrs,
        json={"content": "Server A used Python 3.10 from Jan 2025 to June 2026."},
    )
    client.post(
        f"/api/projects/{pid}/memories/ingest",
        headers=hdrs,
        json={"content": "Server A migrated to Python 3.12 in June 2026."},
    )

    bad_resp = client.post(
        f"/api/projects/{pid}/memories/ingest",
        headers=hdrs,
        json={
            "content": "Server A uses Python 3.11.",
            "valid_from": "2026-06-01T12:00:00Z",
            "valid_to": "2026-01-01T12:00:00Z",
        },
    )
    assert bad_resp.status_code == 422

    tl_2025 = client.get(
        f"/api/projects/{pid}/timeline",
        headers=hdrs,
        params={"subject": "server a", "as_of": "2025-03-01T12:00:00Z"},
    ).json()
    assert any(item["claim"]["value"] == "3.10" for item in tl_2025)
    assert all(item["claim"]["value"] != "3.12" for item in tl_2025)


def test_earlier_period_historical_claim_vs_overlap_and_current_updates():
    mesh = MemoryMesh()

    # 1. Existing newer current memory: June 1, 2026 -> Python 3.14
    r_314 = mesh.ingest(
        "Server A uses Python 3.14 since June 1, 2026.",
        source_id="ops:june-deploy",
        source_type=SourceType.OFFICIAL_OPS_LOG,
        evidence="release-tag-3.14",
    )
    assert r_314.action == DecisionAction.ADD
    assert r_314.memory.status == MemoryStatus.CURRENT
    assert r_314.memory.valid_from == datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc)
    assert r_314.memory.valid_until is None

    # 2. Compatible earlier-period claim: January 1, 2026 -> Python 3.10
    r_310 = mesh.ingest(
        "Server A uses Python 3.10 since January 1, 2026.",
        source_id="docs:jan-audit",
        source_type=SourceType.DOCUMENTATION,
        evidence="audit-log-jan",
    )
    assert r_310.action == DecisionAction.ADD  # NOT rejected as stale!
    assert r_310.memory.status == MemoryStatus.HISTORICAL
    assert r_310.memory.valid_from == datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    assert r_310.memory.valid_until == datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc)
    assert r_310.memory.superseded_by == r_314.memory.id
    assert r_310.memory.source == "docs:jan-audit"
    assert r_310.memory.recorded_at is not None

    # Newer current memory remains untouched as CURRENT
    cur_314 = mesh.get_memory(r_314.memory.id)
    assert cur_314.status == MemoryStatus.CURRENT
    assert cur_314.valid_until is None

    # Queries distinguish March (3.10 historical) vs current (3.14)
    q_mar = mesh.query("What Python version was Server A using in March 2026?")
    assert len(q_mar.results) == 1
    assert q_mar.results[0].memory.value == "3.10"
    assert q_mar.results[0].memory.status == MemoryStatus.HISTORICAL

    q_now = mesh.query("What Python version does Server A currently use?")
    assert len(q_now.results) == 1
    assert q_now.results[0].memory.value == "3.14"

    # 3. Overlapping contradictory historical claim (March 1, 2026 overlaps Jan 1 -> Jun 1)
    r_overlap = mesh.ingest(
        "Server A uses Python 3.12 since March 1, 2026.",
        source_id="user:bob",
        source_type=SourceType.USER_STATEMENT,
    )
    assert r_overlap.action == DecisionAction.COEXIST
    assert r_overlap.memory.status == MemoryStatus.PENDING_VERIFICATION
    assert r_overlap.memory.needs_review is True
    assert mesh.get_memory(r_314.memory.id).status == MemoryStatus.CURRENT

    # 4. Ambiguous historical claim with missing date -> flagged PENDING_VERIFICATION
    r_ambig = mesh.ingest(
        "Server A previously used Python 3.9.",
        source_id="user:carol",
        source_type=SourceType.USER_STATEMENT,
    )
    assert r_ambig.memory.status == MemoryStatus.PENDING_VERIFICATION
    assert r_ambig.memory.needs_review is True

    # 5. Genuine current-state update -> replaces 3.14 cleanly
    r_315 = mesh.ingest(
        "Server A migrated to Python 3.15.",
        source_id="ops:dec-deploy",
        source_type=SourceType.OFFICIAL_OPS_LOG,
        valid_from=utc(2026, 11, 1),
    )
    assert r_315.action == DecisionAction.REPLACE
    assert r_315.memory.status == MemoryStatus.CURRENT
    assert mesh.get_memory(r_314.memory.id).status == MemoryStatus.HISTORICAL


def test_future_dated_memories_schedule_without_overwriting_current_truth():
    """Future-dated facts are stored as SCHEDULED, keep current truth active until valid_from, and answer future queries."""
    mesh = MemoryMesh()

    r_curr = mesh.ingest(
        "Server A migrated to Python 3.12.",
        source_id="ci:deploy-2026-06",
        source_type=SourceType.CI_CD_PIPELINE,
        valid_from=utc(2026, 6, 1),
        recorded_at=utc(2026, 12, 2),
    )
    assert r_curr.memory.status == MemoryStatus.CURRENT

    # 1. Inject a future-dated upgrade via natural language ("will migrate to ... starting March 1, 2027")
    r_fut = mesh.ingest(
        "Server A will migrate to Python 3.13 starting March 1, 2027.",
        source_id="ops:roadmap",
        source_type=SourceType.OFFICIAL_OPS_LOG,
        recorded_at=utc(2026, 12, 2),
    )
    assert r_fut.action == DecisionAction.REPLACE
    assert r_fut.memory.status == MemoryStatus.SCHEDULED
    assert r_fut.memory.value == "3.13"
    assert r_fut.memory.valid_from.date().isoformat() == "2027-03-01"

    # Active 2026 memory must still be CURRENT right now, bounded by valid_to = 2027-03-01
    curr_now = mesh.get_memory(r_curr.memory.id)
    assert curr_now.status == MemoryStatus.CURRENT
    assert curr_now.valid_until.date().isoformat() == "2027-03-01"

    # Current query (today) returns 3.12, NOT scheduled 3.13
    q_today = mesh.query("What Python version does Server A use?")
    assert len(q_today.results) == 1
    assert q_today.results[0].memory.value == "3.12"

    # Point-in-time query in April 2027 returns scheduled 3.13
    q_apr_2027 = mesh.query("What Python version will Server A use in April 2027?")
    assert len(q_apr_2027.results) == 1
    assert q_apr_2027.results[0].memory.value == "3.13"
    assert q_apr_2027.results[0].memory.status == MemoryStatus.SCHEDULED

    # Future "When will..." query answers directly
    q_when_fut = mesh.query("When will Server A upgrade Python?")
    assert "Mar 01, 2027" in q_when_fut.answer

    # 2. Injecting a present-day memory for an entity that ALREADY has a scheduled future memory must NOT fail as stale
    r_b_fut = mesh.ingest(
        "Server B will use PostgreSQL 17 starting January 15, 2027.",
        source_id="ops:db-plan",
        source_type=SourceType.OFFICIAL_OPS_LOG,
        recorded_at=utc(2026, 12, 2),
    )
    assert r_b_fut.memory.status == MemoryStatus.SCHEDULED

    r_b_now = mesh.ingest(
        "Server B uses PostgreSQL 16.",
        source_id="ops:db-live",
        source_type=SourceType.OFFICIAL_OPS_LOG,
        recorded_at=utc(2026, 12, 2),
    )
    assert r_b_now.action == DecisionAction.ADD
    assert r_b_now.memory.status == MemoryStatus.CURRENT
    assert r_b_now.memory.valid_until.date().isoformat() == "2027-01-15"

    # 3. Low-reliability rumor claiming a conflicting future date is still REJECTED
    r_rumor_fut = mesh.ingest(
        "Server A will use Python 2.7 starting March 1, 2027.",
        source_id="chat:rumor-2027",
        source_type=SourceType.RUMOR,
        recorded_at=utc(2026, 12, 2),
    )
    assert r_rumor_fut.action == DecisionAction.REJECT
    assert r_rumor_fut.memory.status == MemoryStatus.REJECTED

    # 4. Non-planned past/present claim with future event_time (e.g. 2027-12-02) is REJECTED by future-date gatekeeper
    r_unplanned_fut = mesh.ingest(
        "Server A migrated to Python 3.14.",
        source_id="user:dave",
        source_type=SourceType.USER_STATEMENT,
        valid_from=utc(2027, 12, 2),
        recorded_at=utc(2026, 12, 2),
        is_planned=False,
    )
    assert r_unplanned_fut.action == DecisionAction.REJECT
    assert r_unplanned_fut.verdict == "REJECTED"
    assert r_unplanned_fut.memory.status == MemoryStatus.REJECTED
    assert "Future-dated:" in (r_unplanned_fut.memory.rejected_reason or "")
    date_chk = next(c for c in r_unplanned_fut.gatekeeper_checks if c.name == "Date")
    assert date_chk.passed is False

    # 4b. Even +6 minutes ahead of server now is rejected unless tense=planned
    from datetime import timedelta

    r_plus6 = mesh.ingest(
        "Server A uses Python 3.14.",
        source_id="user:dave",
        source_type=SourceType.USER_STATEMENT,
        valid_from=utc(2026, 12, 2) + timedelta(minutes=6),
        recorded_at=utc(2026, 12, 2),
        is_planned=False,
    )
    assert r_plus6.action == DecisionAction.REJECT
    assert r_plus6.memory.status == MemoryStatus.REJECTED

    # 5. Same explicit 2027-12-02 future date marked is_planned=True succeeds as SCHEDULED
    r_planned_flag = mesh.ingest(
        "Server A will migrate to Python 3.14.",
        source_id="ops:roadmap",
        source_type=SourceType.OFFICIAL_OPS_LOG,
        valid_from=utc(2027, 12, 2),
        recorded_at=utc(2026, 12, 2),
        is_planned=True,
    )
    assert r_planned_flag.verdict == "SCHEDULED"
    assert "Scheduled for 2027-12-02" in r_planned_flag.rationale
    assert "unchanged" in r_planned_flag.rationale
    assert r_planned_flag.memory.status == MemoryStatus.SCHEDULED
    conflict_chk = next(c for c in r_planned_flag.gatekeeper_checks if c.name == "Conflict")
    assert "Scheduled for 2027-12-02" in conflict_chk.detail
    assert next(c for c in r_planned_flag.gatekeeper_checks if c.name == "Date").passed is True


def test_tech_registry_eol_warnings_and_temporal_impossibility():
    mesh = MemoryMesh()

    # Alias lookup ("py") + nonexistent future version
    reg_ok = mesh.check_registry("py", "3.13")
    assert reg_ok.canonical_product == "python"
    assert reg_ok.status == "valid"

    reg_fake = mesh.check_registry("python", "3.17")
    assert reg_fake.status == "future_version_not_released"

    # Temporal impossibility: Python 3.13 released Oct 2024 cannot be running in Jan 2022
    r_impossible = mesh.ingest(
        "Server A used Python 3.13 in Jan 2022.",
        source_id="ops:audit",
        source_type=SourceType.OFFICIAL_OPS_LOG,
        recorded_at=utc(2026, 12, 2),
    )
    assert r_impossible.action == DecisionAction.REJECT
    assert r_impossible.memory.status == MemoryStatus.REJECTED
    assert "Temporal impossibility" in (r_impossible.memory.rejected_reason or "")

    # EOL version is accepted with an EOL warning attached
    r_eol = mesh.ingest(
        "Legacy Server uses Python 3.8.",
        source_id="ops:inventory",
        source_type=SourceType.OFFICIAL_OPS_LOG,
        recorded_at=utc(2026, 12, 2),
    )
    assert r_eol.action == DecisionAction.ADD
    assert r_eol.memory.status == MemoryStatus.CURRENT
    assert any("EOL warning" in note for note in r_eol.memory.impact_notes)
