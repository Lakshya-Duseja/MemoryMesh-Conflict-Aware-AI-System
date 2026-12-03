"""High-level MemoryMesh orchestrator API."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from memorymesh.contradiction import ContradictionEngine
from memorymesh.extractor import split_compound_claims
from memorymesh.graph import MemoryGraph
from memorymesh.models import (
    AuditLogEntry,
    ConflictRecord,
    ConflictResolveRequest,
    IngestResult,
    MemoryIngestRequest,
    MemoryNode,
    MemoryStatus,
    RetrievalQuery,
    RetrievalResponse,
    SourceRecord,
    SourceType,
    UserTrustReport,
    new_id,
    utc_now,
)
from memorymesh.registry import RegistryCheckResult, TechRegistry
from memorymesh.retrieval import ContextAwareRetriever
from memorymesh.storage import MemoryStore, ProjectScopedStore
from memorymesh.temporal import build_timeline, filter_memories_at


class MemoryMesh:
    """Conflict-aware long-term AI memory system."""

    def __init__(
        self,
        db_path: Optional[str | Path] = None,
        *,
        store: Optional[MemoryStore] = None,
        project_id: Optional[str] = None,
        registry: Optional[TechRegistry] = None,
    ) -> None:
        base_store = store if store is not None else MemoryStore(db_path=db_path)
        self.root_store = base_store
        self.project_id = project_id or "default"
        self.store: Any = (
            ProjectScopedStore(base_store, self.project_id) if project_id is not None else base_store
        )
        self.graph = MemoryGraph(self.store)
        self.contradiction_engine = ContradictionEngine(self.store, self.graph, registry=registry)
        self.retriever = ContextAwareRetriever(self.store, self.graph)

    def ingest(
        self,
        content: str,
        *,
        source_id: str = "user:default",
        source_type: SourceType = SourceType.USER_STATEMENT,
        reliability: Optional[float] = None,
        valid_from: Optional[datetime] = None,
        valid_to: Optional[datetime] = None,
        recorded_at: Optional[datetime] = None,
        client_timestamp: Optional[datetime] = None,
        is_planned: bool = False,
        context: Optional[dict[str, str]] = None,
        depends_on: Optional[list[str]] = None,
        evidence: Optional[str] = None,
        tags: Optional[list[str]] = None,
    ) -> IngestResult:
        """Ingest a new memory claim through extraction, temporal, contradiction, and graph pipelines."""
        req = MemoryIngestRequest(
            content=content,
            source_id=source_id,
            source_type=source_type,
            reliability=reliability,
            valid_from=valid_from,
            valid_to=valid_to,
            recorded_at=recorded_at,
            client_timestamp=client_timestamp,
            is_planned=is_planned,
            context=context or {},
            depends_on=depends_on or [],
            evidence=evidence,
            tags=tags or [],
        )
        return self.contradiction_engine.evaluate_and_ingest(req)

    def ingest_request(self, req: MemoryIngestRequest) -> IngestResult:
        """Ingest a pre-built MemoryIngestRequest."""
        return self.contradiction_engine.evaluate_and_ingest(req)

    def ingest_compound(self, req: MemoryIngestRequest) -> list[IngestResult]:
        """Split multi-context statements (e.g. 'X in production, but Y in testing') and ingest each clause."""
        clauses = split_compound_claims(req.content)
        results: list[IngestResult] = []
        for clause in clauses:
            sub_req = req.model_copy(update={"content": clause})
            results.append(self.contradiction_engine.evaluate_and_ingest(sub_req))
        return results

    def query(
        self,
        query: str,
        *,
        context: Optional[dict[str, str]] = None,
        as_of: Optional[datetime] = None,
        include_historical: bool = False,
        include_scheduled: bool = False,
        include_disputed: bool = True,
        include_rejected: bool = False,
        min_confidence: float = 0.0,
        top_k: int = 5,
        subject_filter: Optional[str] = None,
    ) -> RetrievalResponse:
        """Perform context-aware and temporally valid memory retrieval."""
        req = RetrievalQuery(
            query=query,
            context=context or {},
            as_of=as_of,
            include_historical=include_historical,
            include_scheduled=include_scheduled,
            include_disputed=include_disputed,
            include_rejected=include_rejected,
            min_confidence=min_confidence,
            top_k=top_k,
            subject_filter=subject_filter,
        )
        return self.retriever.retrieve(req)

    def timeline(
        self,
        subject: Optional[str] = None,
        attribute: Optional[str] = None,
        as_of: Optional[datetime] = None,
    ) -> list[MemoryNode]:
        """Return chronological memory timeline (optionally filtered by subject, attribute, and point-in-time)."""
        memories = self.store.list_memories()
        if as_of is not None:
            memories = filter_memories_at(
                memories,
                as_of=as_of,
                include_historical=False,
                include_disputed=True,
                include_rejected=False,
            )
        ordered = build_timeline(memories, subject=subject)
        if attribute is not None:
            attr_norm = attribute.strip().lower()
            ordered = [m for m in ordered if m.claim.attribute == attr_norm]
        return ordered

    def get_memory(self, memory_id: str) -> Optional[MemoryNode]:
        return self.store.get_memory(memory_id)

    def delete_memory(
        self,
        memory_id: str,
        *,
        deleted_by: str = "system",
        user_id: Optional[str] = None,
    ) -> list[str]:
        """Remove a memory, clean connected edges/conflicts, restore orphaned prior truths, and log audit."""
        target = self.store.get_memory(memory_id)
        if not target:
            raise KeyError(f"Memory '{memory_id}' not found")

        removed = self.store.delete_memory(memory_id)
        if not removed:
            raise KeyError(f"Memory '{memory_id}' not found")

        remaining_conflicts = self.store.list_conflicts()
        restored_ids: list[str] = []
        for sib in self.store.list_memories():
            dirty = False
            if sib.superseded_by == memory_id:
                sib.superseded_by = None
                dirty = True
                if sib.status == MemoryStatus.HISTORICAL:
                    sib.status = MemoryStatus.CURRENT
                    sib.temporal.valid_to = None
                    sib.status_reason = "Restored to active after superseding memory was removed."
                    restored_ids.append(sib.id)
            if sib.modified_by == memory_id:
                sib.modified_by = None
                dirty = True
            if sib.status in (MemoryStatus.DISPUTED, MemoryStatus.PENDING_VERIFICATION):
                has_other_conflict = any(
                    (c.incoming_memory_id == sib.id or c.existing_memory_id == sib.id)
                    and not str(c.rationale or "").startswith(("[RESOLVED", "[DISMISSED"))
                    for c in remaining_conflicts
                )
                if not has_other_conflict:
                    sib.status = MemoryStatus.CURRENT
                    sib.needs_review = False
                    sib.status_reason = "Restored to active after conflicting memory was removed."
                    dirty = True
                    if sib.id not in restored_ids:
                        restored_ids.append(sib.id)
            if dirty:
                sib.updated_at = utc_now()
                self.store.save_memory(sib)

        self.graph.rebuild()
        self.store.save_audit_log(
            AuditLogEntry(
                id=new_id("aud"),
                project_id=target.project_id,
                user_id=user_id,
                author_name=deleted_by,
                memory_id=memory_id,
                input_text=target.content,
                candidates=restored_ids,
                decision="DELETE",
                verdict="DELETED",
                rule_fired="manual_removal",
                reason=f"Removed memory '{target.content}' by {deleted_by}."
                + (f" Restored {len(restored_ids)} prior memory(s)." if restored_ids else ""),
            )
        )
        return restored_ids

    def list_memories(
        self,
        status: Optional[MemoryStatus] = None,
        subject: Optional[str] = None,
    ) -> list[MemoryNode]:
        statuses = {status} if status else None
        return self.store.list_memories(statuses=statuses, subject=subject)

    def list_conflicts(self) -> list[ConflictRecord]:
        return self.store.list_conflicts()

    def list_audit_log(self) -> list[AuditLogEntry]:
        return self.store.list_audit_log()

    def list_sources(self) -> list[SourceRecord]:
        return self.store.list_sources()

    def resolve_conflict(self, conflict_id: str, resolve_req: ConflictResolveRequest) -> ConflictRecord:
        return self.contradiction_engine.resolve_conflict(conflict_id, resolve_req)

    def check_registry(
        self,
        product: str,
        version: str,
        as_of: Optional[datetime] = None,
    ) -> RegistryCheckResult:
        return self.contradiction_engine.registry.check_version(product, version, event_time=as_of)

    def user_trust_reports(self) -> list[UserTrustReport]:
        return self.contradiction_engine.get_user_trust_reports()

    def export_graph(self, include_entities: bool = True) -> dict[str, Any]:
        return self.graph.to_export_dict(include_entities=include_entities)

    def get_provenance_audit(self, memory_id: str) -> dict[str, Any]:
        """Return full provenance, lineage, conflicts, and dependency impact for a memory."""
        mem = self.store.get_memory(memory_id)
        if not mem:
            return {}
        lineage = self.graph.get_lineage(memory_id)
        conflicts = [
            c
            for c in self.store.list_conflicts()
            if c.incoming_memory_id == memory_id or c.existing_memory_id == memory_id
        ]
        return {
            "memory": mem,
            "provenance": mem.provenance,
            "confidence_breakdown": mem.confidence_breakdown,
            "lineage": [m.id for m in lineage],
            "conflicts": conflicts,
            "dependencies": self.graph.get_dependencies_of(memory_id),
            "dependents": [d.id for d in self.graph.get_dependents(memory_id)],
            "impacted_by_this": self.graph.get_impacted_by(memory_id),
        }

    def summary(self) -> dict[str, Any]:
        """Return high-level health and counts of the memory mesh."""
        mems = self.store.list_memories()
        by_status = {s.value: 0 for s in MemoryStatus}
        needs_review = 0
        for m in mems:
            by_status[m.status.value] += 1
            if m.needs_review:
                needs_review += 1
        return {
            "total_memories": len(mems),
            "by_status": by_status,
            "needs_review_count": needs_review,
            "total_edges": len(self.store.list_edges()),
            "total_conflicts": len(self.store.list_conflicts()),
        }

    def clear(self) -> None:
        self.store.clear()
        self.graph.rebuild()

    def close(self) -> None:
        self.store.close()
