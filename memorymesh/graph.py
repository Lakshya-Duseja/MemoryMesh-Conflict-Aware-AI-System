"""NetworkX-backed MemoryGraph for typed relationships, traversal, and visualization export."""

from __future__ import annotations

from collections import deque
from typing import Any

import networkx as nx

from memorymesh.models import EdgeType, GraphEdge, MemoryNode, MemoryStatus
from memorymesh.storage import MemoryStore


class MemoryGraph:
    """Directed multi-graph over MemoryNodes and Entity nodes."""

    def __init__(self, store: MemoryStore) -> None:
        self.store = store
        self.nx_graph = nx.MultiDiGraph()
        self.rebuild()

    def rebuild(self) -> None:
        """Synchronize NetworkX graph from the backing MemoryStore."""
        self.nx_graph.clear()
        for mem in self.store.list_memories():
            self._add_memory_to_nx(mem)
        for edge in self.store.list_edges():
            self._add_edge_to_nx(edge)

    def _add_memory_to_nx(self, mem: MemoryNode) -> None:
        self.nx_graph.add_node(
            mem.id,
            kind="memory",
            label=mem.content,
            subject=mem.claim.subject,
            attribute=mem.claim.attribute,
            value=mem.claim.value,
            status=mem.status.value,
            confidence=mem.confidence,
            needs_review=mem.needs_review,
        )
        # Ensure canonical entity node exists
        subj_node = f"entity:{mem.claim.subject}"
        if not self.nx_graph.has_node(subj_node):
            self.nx_graph.add_node(subj_node, kind="entity", label=mem.claim.subject)

    def _add_edge_to_nx(self, edge: GraphEdge) -> None:
        self.nx_graph.add_edge(
            edge.source,
            edge.target,
            key=edge.id,
            relation=edge.relation.value,
            reason=edge.reason or "",
            weight=edge.weight,
        )

    def register_memory(self, mem: MemoryNode) -> None:
        self._add_memory_to_nx(mem)

    def add_edge(
        self,
        source: str,
        target: str,
        relation: EdgeType,
        reason: str | None = None,
        weight: float = 1.0,
        metadata: dict[str, Any] | None = None,
    ) -> GraphEdge:
        edge = GraphEdge(
            source=source,
            target=target,
            relation=relation,
            reason=reason,
            weight=weight,
            metadata=metadata or {},
        )
        self.store.save_edge(edge)
        self._add_edge_to_nx(edge)
        return edge

    def get_dependents(self, memory_id: str, max_depth: int = 4) -> list[MemoryNode]:
        """Find all memories that transitively depend on `memory_id` via incoming DEPENDS_ON edges."""
        visited: set[str] = set()
        dependents: list[MemoryNode] = []
        queue: deque[tuple[str, int]] = deque([(memory_id, 0)])

        edges = self.store.list_edges()
        while queue:
            curr_id, depth = queue.popleft()
            if depth >= max_depth:
                continue
            for edge in edges:
                if edge.target == curr_id and edge.relation == EdgeType.DEPENDS_ON:
                    src_id = edge.source
                    if src_id not in visited and src_id != memory_id:
                        visited.add(src_id)
                        node = self.store.get_memory(src_id)
                        if node and node.status != MemoryStatus.REJECTED:
                            dependents.append(node)
                            queue.append((src_id, depth + 1))
        return dependents

    def get_dependencies_of(self, memory_id: str) -> list[str]:
        """Return memory IDs that `memory_id` depends on."""
        return [
            e.target
            for e in self.store.list_edges()
            if e.source == memory_id and e.relation == EdgeType.DEPENDS_ON
        ]

    def get_active_conflicts_for(self, memory_id: str) -> list[str]:
        """Return peer memory IDs currently in an unresolved CONTRADICTS relationship."""
        peers: list[str] = []
        for e in self.store.list_edges():
            if e.relation == EdgeType.CONTRADICTS and not e.metadata.get("resolved", False):
                if e.source == memory_id:
                    peers.append(e.target)
                elif e.target == memory_id:
                    peers.append(e.source)
        return peers

    def get_impacted_by(self, memory_id: str) -> list[str]:
        """Return dependent memory IDs flagged by an IMPACTS edge from `memory_id`."""
        return [
            e.target
            for e in self.store.list_edges()
            if e.source == memory_id and e.relation == EdgeType.IMPACTS
        ]

    def get_lineage(self, memory_id: str) -> list[MemoryNode]:
        """Trace SUPERSEDES / MODIFIES chain starting from `memory_id` back in time."""
        chain: list[MemoryNode] = []
        visited: set[str] = set()
        curr = self.store.get_memory(memory_id)
        edges = self.store.list_edges()

        while curr and curr.id not in visited:
            visited.add(curr.id)
            chain.append(curr)
            prev_id = None
            for e in edges:
                if e.source == curr.id and e.relation in (EdgeType.SUPERSEDES, EdgeType.MODIFIES):
                    prev_id = e.target
                    break
            curr = self.store.get_memory(prev_id) if prev_id else None
        return chain

    def to_export_dict(self, include_entities: bool = True) -> dict[str, Any]:
        """Export graph nodes and edges in a visualization-ready JSON structure."""
        nodes: list[dict[str, Any]] = []
        seen_entities: set[str] = set()

        for mem in self.store.list_memories():
            nodes.append(
                {
                    "id": mem.id,
                    "kind": "memory",
                    "label": mem.content,
                    "subject": mem.claim.subject,
                    "attribute": mem.claim.attribute,
                    "value": mem.claim.value,
                    "status": mem.status.value,
                    "confidence": mem.confidence,
                    "context": mem.context,
                    "needs_review": mem.needs_review,
                    "valid_from": mem.temporal.valid_from.isoformat(),
                    "valid_to": mem.temporal.valid_to.isoformat() if mem.temporal.valid_to else None,
                    "rejected_reason": mem.rejected_reason,
                    "status_reason": mem.status_reason or mem.rejected_reason or (mem.impact_notes[0] if mem.impact_notes else None),
                    "source": mem.primary_source.source_id if mem.primary_source else None,
                    "source_type": mem.primary_source.source_type.value if mem.primary_source else None,
                    "author": mem.primary_source.author if mem.primary_source else None,
                    "user_id": mem.primary_source.user_id if mem.primary_source else None,
                    "role": mem.primary_source.role if mem.primary_source else None,
                }
            )
            if include_entities:
                ent_id = f"entity:{mem.claim.subject}"
                if ent_id not in seen_entities:
                    seen_entities.add(ent_id)
                    nodes.append(
                        {
                            "id": ent_id,
                            "kind": "entity",
                            "label": mem.claim.subject.title(),
                            "status": "entity",
                            "confidence": 1.0,
                        }
                    )

        edges_out: list[dict[str, Any]] = []
        for edge in self.store.list_edges():
            if not include_entities and (
                edge.source.startswith("entity:") or edge.target.startswith("entity:")
            ):
                continue
            edges_out.append(
                {
                    "id": edge.id,
                    "source": edge.source,
                    "target": edge.target,
                    "relation": edge.relation.value,
                    "reason": edge.reason,
                    "metadata": edge.metadata,
                }
            )

        return {
            "nodes": nodes,
            "edges": edges_out,
            "stats": {
                "memory_count": len(self.store.list_memories()),
                "edge_count": len(edges_out),
                "conflict_count": len(self.store.list_conflicts()),
            },
        }
