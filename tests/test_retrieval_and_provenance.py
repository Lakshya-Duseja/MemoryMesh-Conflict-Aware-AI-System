"""Tests for provenance tracking, persistence, graph lineage, and retrieval."""

from pathlib import Path

from memorymesh import MemoryMesh, MemoryStatus, SourceType


def test_sqlite_persistence_and_provenance_audit(tmp_path: Path):
    db_file = tmp_path / "mesh.db"

    mesh1 = MemoryMesh(db_path=db_file)
    r1 = mesh1.ingest(
        "Server A uses Python 3.10.",
        source_id="ci:1",
        source_type=SourceType.CI_CD_PIPELINE,
        evidence="build-100",
    )
    r2 = mesh1.ingest(
        "Server A migrated to Python 3.12.",
        source_id="ci:2",
        source_type=SourceType.CI_CD_PIPELINE,
        evidence="build-200",
    )
    mesh1.close()

    # Reload from SQLite
    mesh2 = MemoryMesh(db_path=db_file)
    audit = mesh2.get_provenance_audit(r2.memory.id)
    assert audit["memory"].id == r2.memory.id
    assert audit["provenance"][0].evidence == "build-200"
    assert audit["lineage"] == [r2.memory.id, r1.memory.id]
    assert len(audit["conflicts"]) == 1
    assert mesh2.get_memory(r1.memory.id).status == MemoryStatus.HISTORICAL
    mesh2.close()
