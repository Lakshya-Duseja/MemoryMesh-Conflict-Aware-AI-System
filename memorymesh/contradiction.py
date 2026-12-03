"""Contradiction detection and resolution engine for MemoryMesh."""

from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from typing import Optional

logger = logging.getLogger("memorymesh.contradiction")

from memorymesh.confidence import resolve_source_reliability, update_memory_confidence
from memorymesh.extractor import extract_claim, extract_inline_context
from memorymesh.graph import MemoryGraph
from memorymesh.models import (
    AuditLogEntry,
    ConflictRecord,
    ConflictResolveRequest,
    DecisionAction,
    EdgeType,
    GatekeeperCheck,
    GraphEdge,
    IngestResult,
    MemoryIngestRequest,
    MemoryNode,
    MemoryStatus,
    ProvenanceRecord,
    SourceRecord,
    StructuredClaim,
    UserTrustReport,
    VerificationStatus,
    _ensure_utc,
    utc_now,
)
from memorymesh.registry import TechRegistry
from memorymesh.storage import MemoryStore
from memorymesh.temporal import (
    has_correction_cue,
    has_future_cue,
    infer_tense,
    is_future_effective,
    is_stale_claim,
    parse_temporal_cues,
)


class ContradictionEngine:
    """Evaluates incoming memories against existing knowledge to decide ADD, REPLACE, MODIFY, COEXIST, or REJECT."""

    def __init__(self, store: MemoryStore, graph: MemoryGraph, registry: Optional[TechRegistry] = None) -> None:
        self.store = store
        self.graph = graph
        self.registry = registry or TechRegistry(store)

    def evaluate_and_ingest(self, req: MemoryIngestRequest) -> IngestResult:
        """Parse an incoming claim, run deterministic gatekeepers, resolve conflicts, and persist."""
        res, tech_note, recorded_at, tense = self._evaluate_core(req)
        finalized = self._finalize_decision_metadata(res, tech_note, recorded_at, tense)
        self._record_source_and_audit(req, finalized, recorded_at)
        return finalized

    @staticmethod
    def _infer_rule_fired(res: IngestResult) -> str:
        checks_by_name = {c.name: c for c in res.gatekeeper_checks}
        if not checks_by_name.get("Date", GatekeeperCheck(name="Date", passed=True, detail="")).passed:
            return "temporal_future_date_gatekeeper"
        if not checks_by_name.get("Tech Registry", GatekeeperCheck(name="Tech Registry", passed=True, detail="")).passed:
            return "tech_registry_plausibility"
        if not checks_by_name.get("Trust", GatekeeperCheck(name="Trust", passed=True, detail="")).passed:
            return "trust_insufficient_corroboration"
        if res.verdict == "DISPUTED":
            return "equal_trust_dispute"
        if res.verdict == "SCHEDULED":
            return "future_scheduled"
        if res.impacted_dependents:
            return "authority_supersede_with_dependency_impact"
        if res.verdict == "REPLACED":
            return "authority_supersede"
        if res.verdict == "COEXISTS":
            return "contextual_coexistence"
        if res.verdict == "MODIFIED":
            return "claim_refinement"
        if res.verdict == "REJECTED":
            return "contradiction_rejected"
        return "gatekeeper_accepted"

    def _record_source_and_audit(
        self,
        req: MemoryIngestRequest,
        res: IngestResult,
        recorded_at: datetime,
    ) -> None:
        prov = res.memory.primary_source
        if hasattr(self.store, "save_source"):
            self.store.save_source(
                SourceRecord(
                    project_id=res.memory.project_id,
                    user_id=req.user_id,
                    role=req.project_role,
                    trust_score=prov.reliability if prov else res.memory.confidence,
                    channel=req.channel,
                    raw_text=req.content.strip(),
                    client_timestamp=req.client_timestamp,
                    server_timestamp=recorded_at,
                )
            )
        if hasattr(self.store, "save_audit_log"):
            candidates = list(dict.fromkeys([c.existing_memory_id for c in res.conflicts] + res.affected_memories))
            self.store.save_audit_log(
                AuditLogEntry(
                    project_id=res.memory.project_id,
                    user_id=req.user_id or req.source_id,
                    author_name=req.author or (prov.author if prov else None) or req.source_id,
                    memory_id=res.memory.id,
                    input_text=req.content.strip(),
                    candidates=candidates,
                    decision=res.action.value,
                    verdict=res.verdict or res.action.value.upper(),
                    reason=res.rationale,
                    rule_fired=self._infer_rule_fired(res),
                    timestamp=recorded_at,
                )
            )

    def _evaluate_core(self, req: MemoryIngestRequest) -> tuple[IngestResult, str, datetime, str]:
        _, inline_ctx = extract_inline_context(req.content)
        merged_context = {**inline_ctx, **{k.lower(): v.lower() for k, v in req.context.items()}}

        recorded_at = _ensure_utc(req.recorded_at) if req.recorded_at else utc_now()
        claim = extract_claim(req.content)
        latest_resolved_note: Optional[str] = None
        if claim.attribute.startswith("runtime:") and claim.value == "latest":
            product = claim.attribute.split(":", 1)[1]
            latest_info = self.registry.get_latest_released_version(product, as_of=recorded_at)
            if latest_info is not None:
                latest_ver, _, reg_src = latest_info
                claim.value = latest_ver
                claim.qualifiers["resolved_from"] = "latest"
                if latest_ver not in claim.entities:
                    claim.entities.append(latest_ver)
                latest_resolved_note = (
                    f"Resolved 'latest {product}' via TechRegistry ({reg_src}) -> {product.title()} {latest_ver}."
                )
        temporal = parse_temporal_cues(
            req.content,
            explicit_valid_from=req.valid_from,
            explicit_valid_to=req.valid_to,
            reference_time=recorded_at,
        )
        tense = infer_tense(req.content, temporal, explicit_tense=req.tense, is_planned=req.is_planned)
        reliability = resolve_source_reliability(req.source_type, req.reliability)
        if req.reliability is None:
            reliability = self._apply_user_trust_penalty(req.source_id, reliability)

        prov = ProvenanceRecord(
            source_id=req.source_id,
            source_type=req.source_type,
            reliability=reliability,
            recorded_at=recorded_at,
            evidence=req.evidence,
            author=req.author or req.source_id,
            user_id=req.user_id,
            role=req.project_role,
        )

        incoming = MemoryNode(
            content=req.content.strip(),
            claim=claim,
            status=MemoryStatus.CURRENT,
            temporal=temporal,
            context=merged_context,
            provenance=[prov],
            status_reason=latest_resolved_note,
            tags=list(req.tags),
            recorded_at=recorded_at,
            created_at=recorded_at,
            updated_at=recorded_at,
        )
        if req.client_timestamp is not None:
            skew_min = abs((_ensure_utc(req.client_timestamp) - recorded_at).total_seconds()) / 60.0
            if skew_min > 10.0:
                incoming.impact_notes.append(
                    f"Clock skew warning: client clock differed from server UTC by {int(skew_min)} min; server time enforced."
                )

        update_memory_confidence(incoming, reference_time=recorded_at)

        is_future = is_future_effective(incoming.temporal, recorded_at, req.content)
        is_planned_claim = tense == "planned"
        tech_note = "Non-runtime claim (no version check required)"

        # 0a. Temporal gatekeeper: reject non-planned past/present facts dated after server now + 5 min
        if is_future and not is_planned_claim:
            if "future_date_violation" not in incoming.tags:
                incoming.tags.append("future_date_violation")
            res = self._reject_implausible(
                incoming,
                None,
                (
                    f"Future-dated: you claimed {incoming.temporal.valid_from.date().isoformat()}, "
                    f"today is {recorded_at.date().isoformat()} (only tense=planned may use a future date)."
                ),
                conflict_type="future_dated_claim",
            )
            return res, tech_note, recorded_at, tense

        # 0b. TechRegistry & release plausibility check (with EOL warnings and temporal-impossibility blocks)
        plausibility_issue, tech_note = self._check_plausibility_with_note(
            incoming, req.evidence, is_planned=is_planned_claim
        )
        if plausibility_issue is not None:
            anchor_mem, reason = plausibility_issue
            if "fake_version_violation" not in incoming.tags:
                incoming.tags.append("fake_version_violation")
            res = self._reject_implausible(incoming, anchor_mem, reason)
            return res, tech_note, recorded_at, tense

        res = self._evaluate_candidates(
            req,
            incoming,
            claim,
            reliability,
            recorded_at,
            is_future,
        )
        if latest_resolved_note:
            tech_note = latest_resolved_note
            if res.action != DecisionAction.REJECT and latest_resolved_note not in res.rationale:
                res.rationale = f"{latest_resolved_note} {res.rationale}"
        return res, tech_note, recorded_at, tense

    def _evaluate_candidates(
        self,
        req: MemoryIngestRequest,
        incoming: MemoryNode,
        claim: StructuredClaim,
        reliability: float,
        recorded_at: datetime,
        is_future: bool,
    ) -> IngestResult:
        prov = incoming.provenance[0]
        # Find active/scheduled candidate memories for the same subject + attribute (or high overlap)
        candidates = self._find_candidates(incoming)
        created_edges: list[GraphEdge] = []
        conflicts: list[ConflictRecord] = []
        affected_ids: list[str] = []
        impacted_ids: list[str] = []

        if not candidates:
            # Handle explicit historical assertion vs ambiguous undated historical claim vs future-scheduled claim
            if is_future:
                incoming.status = MemoryStatus.SCHEDULED
                rationale = (
                    f"Scheduled future memory (effective {incoming.temporal.valid_from.date().isoformat()}); "
                    f"no conflicting memories found."
                )
            elif incoming.temporal.is_historical_assertion and incoming.temporal.valid_to is not None:
                incoming.status = MemoryStatus.HISTORICAL
                rationale = "No conflicting or overlapping existing memories found; stored as historical memory."
            elif (
                incoming.temporal.is_historical_assertion
                and not incoming.temporal.has_explicit_date
                and incoming.temporal.valid_to is None
            ):
                incoming.status = MemoryStatus.PENDING_VERIFICATION
                incoming.needs_review = True
                incoming.impact_notes.append(
                    "Historical claim lacks valid_from / valid_until dates; clarification needed."
                )
                update_memory_confidence(incoming, active_contradictions=1, reference_time=recorded_at)
                rationale = "Historical claim lacks explicit dates; stored for verification."
            else:
                rationale = "No conflicting or overlapping existing memories found; added as new memory."
            self.store.save_memory(incoming)
            self.graph.register_memory(incoming)
            created_edges.append(
                self.graph.add_edge(incoming.id, f"entity:{claim.subject}", EdgeType.ABOUT)
            )
            dep_edges, dep_warnings = self._wire_dependencies(incoming, req.depends_on)
            created_edges.extend(dep_edges)
            if dep_warnings:
                incoming.needs_review = True
                incoming.impact_notes.extend(dep_warnings)
                self.store.save_memory(incoming)
                self.graph.register_memory(incoming)
            self._log_decision("ACCEPT", incoming, rationale)
            return IngestResult(
                memory=incoming,
                action=DecisionAction.ADD,
                rationale=rationale,
                edges_created=created_edges,
            )

        # Evaluate against candidates (prefer exact context match and active/scheduled status matching claim timeframe)
        candidates.sort(
            key=lambda m: (
                self._context_relation(incoming.context, m.context) == "overlapping",
                m.status == MemoryStatus.SCHEDULED if is_future else m.status == MemoryStatus.CURRENT,
                m.status == MemoryStatus.CURRENT,
                m.confidence,
                _ensure_utc(m.temporal.valid_from),
            ),
            reverse=True,
        )

        primary = candidates[0]
        ctx_rel = self._context_relation(incoming.context, primary.context)

        # 1. Disjoint or specialized context -> COEXIST
        if ctx_rel == "disjoint":
            self.store.save_memory(incoming)
            self.graph.register_memory(incoming)
            created_edges.append(
                self.graph.add_edge(incoming.id, f"entity:{claim.subject}", EdgeType.ABOUT)
            )
            for peer in candidates:
                if self._context_relation(incoming.context, peer.context) == "disjoint":
                    created_edges.append(
                        self.graph.add_edge(
                            incoming.id,
                            peer.id,
                            EdgeType.COEXISTS_WITH,
                            reason="Distinct non-overlapping contexts",
                        )
                    )
                    affected_ids.append(peer.id)
                    conflicts.append(
                        self._record_conflict(
                            incoming.id,
                            peer.id,
                            DecisionAction.COEXIST,
                            "contextual_coexistence",
                            f"Contexts {incoming.context} and {peer.context} are disjoint; both truths remain valid.",
                        )
                    )
            dep_edges, _ = self._wire_dependencies(incoming, req.depends_on)
            created_edges.extend(dep_edges)
            rationale = f"Coexists with {len(affected_ids)} memory(s) because contexts are disjoint ({incoming.context} vs {primary.context})."
            self._log_decision("COEXIST", incoming, rationale)
            return IngestResult(
                memory=incoming,
                action=DecisionAction.COEXIST,
                rationale=rationale,
                affected_memories=affected_ids,
                conflicts=conflicts,
                edges_created=created_edges,
            )

        if ctx_rel == "specialized" and not claim.is_transition and not self._is_same_claim_value(claim, primary.claim):
            self.store.save_memory(incoming)
            self.graph.register_memory(incoming)
            created_edges.append(
                self.graph.add_edge(incoming.id, f"entity:{claim.subject}", EdgeType.ABOUT)
            )
            created_edges.append(
                self.graph.add_edge(
                    incoming.id,
                    primary.id,
                    EdgeType.COEXISTS_WITH,
                    reason="Context-specialized override coexists with general rule",
                )
            )
            conf = self._record_conflict(
                incoming.id,
                primary.id,
                DecisionAction.COEXIST,
                "context_specialization",
                f"Scoped claim ({incoming.context or 'global'}) coexists alongside ({primary.context or 'global'}).",
            )
            rationale = f"Coexists as a context-specific rule ({incoming.context or 'global'}) alongside general claim ({primary.context or 'global'})."
            self._log_decision("COEXIST", incoming, rationale)
            return IngestResult(
                memory=incoming,
                action=DecisionAction.COEXIST,
                rationale=rationale,
                affected_memories=[primary.id],
                conflicts=[conf],
                edges_created=created_edges,
            )

        # 2. Same value & polarity -> Temporal Correction OR Refinement OR Corroboration
        if self._is_same_claim_value(claim, primary.claim):
            is_temporal_correction = (
                (has_correction_cue(req.content) or req.valid_from is not None or incoming.temporal.temporal_expression is not None)
                and _ensure_utc(incoming.temporal.valid_from) != _ensure_utc(primary.temporal.valid_from)
                and _ensure_utc(incoming.temporal.valid_from) < _ensure_utc(primary.temporal.valid_from)
            )
            if is_temporal_correction:
                old_vf = _ensure_utc(primary.temporal.valid_from)
                new_vf = _ensure_utc(incoming.temporal.valid_from)
                primary.temporal.valid_from = new_vf
                if all(p.source_id != prov.source_id for p in primary.provenance):
                    primary.provenance.append(prov)
                else:
                    primary.provenance.append(prov)
                primary.updated_at = recorded_at
                update_memory_confidence(primary, reference_time=recorded_at)
                self.store.save_memory(primary)
                self.graph.register_memory(primary)

                # Adjust any historical predecessor that was superseded by `primary`
                adjusted_ids: list[str] = [primary.id]
                for hist in self.store.list_memories(statuses={MemoryStatus.HISTORICAL}):
                    if hist.superseded_by == primary.id:
                        hist.temporal.valid_to = new_vf
                        hist.updated_at = recorded_at
                        self.store.save_memory(hist)
                        self.graph.register_memory(hist)
                        adjusted_ids.append(hist.id)

                conf = self._record_conflict(
                    incoming.id,
                    primary.id,
                    DecisionAction.MODIFY,
                    "temporal_correction",
                    f"Corrected valid_from of '{primary.content}' from {old_vf.date()} to {new_vf.date()} "
                    f"(correction recorded at {recorded_at.date()}).",
                )
                rationale = (
                    f"Corrected historical validity of {primary.id}: valid_from updated from {old_vf.date()} "
                    f"to {new_vf.date()} while preserving correction recorded_at={recorded_at.date()}."
                )
                self._log_decision("MODIFY", primary, rationale)
                return IngestResult(
                    memory=primary,
                    action=DecisionAction.MODIFY,
                    rationale=rationale,
                    affected_memories=adjusted_ids,
                    conflicts=[conf],
                    edges_created=[],
                )

            if self._adds_refinement(claim, primary.claim, incoming.content, primary.content):
                # Create refined revision node inheriting provenance
                merged_prov = list(primary.provenance) + [prov]
                incoming.provenance = merged_prov
                update_memory_confidence(incoming)

                primary.status = MemoryStatus.HISTORICAL
                primary.temporal.valid_to = incoming.temporal.valid_from
                primary.modified_by = incoming.id
                self.store.save_memory(primary)
                self.store.save_memory(incoming)
                self.graph.register_memory(primary)
                self.graph.register_memory(incoming)

                created_edges.append(
                    self.graph.add_edge(incoming.id, f"entity:{claim.subject}", EdgeType.ABOUT)
                )
                created_edges.append(
                    self.graph.add_edge(
                        incoming.id,
                        primary.id,
                        EdgeType.MODIFIES,
                        reason="Refined existing memory with additional qualifiers/details",
                    )
                )
                conf = self._record_conflict(
                    incoming.id,
                    primary.id,
                    DecisionAction.MODIFY,
                    "refinement",
                    f"Refined '{primary.content}' with richer qualifiers ({claim.qualifiers}).",
                    confidence_delta=round(incoming.confidence - primary.confidence, 4),
                )
                rationale = f"Modified existing memory {primary.id} by adding precision/qualifiers while preserving revision lineage."
                self._log_decision("MODIFY", incoming, rationale)
                return IngestResult(
                    memory=incoming,
                    action=DecisionAction.MODIFY,
                    rationale=rationale,
                    affected_memories=[primary.id],
                    conflicts=[conf],
                    edges_created=created_edges,
                )

            # Exact reaffirmation from same or new source -> corroborate existing memory
            if all(p.source_id != prov.source_id for p in primary.provenance):
                primary.provenance.append(prov)
            old_conf = primary.confidence
            primary.updated_at = incoming.created_at
            update_memory_confidence(primary)
            self.store.save_memory(primary)
            self.graph.register_memory(primary)
            conf = self._record_conflict(
                incoming.id,
                primary.id,
                DecisionAction.MODIFY,
                "corroboration",
                f"Corroborated existing memory from source '{prov.source_id}'.",
                confidence_delta=round(primary.confidence - old_conf, 4),
            )
            rationale = f"Corroborated existing memory {primary.id}; confidence updated from {old_conf:.2f} to {primary.confidence:.2f}."
            self._log_decision("MODIFY", primary, rationale)
            return IngestResult(
                memory=primary,
                action=DecisionAction.MODIFY,
                rationale=rationale,
                affected_memories=[primary.id],
                conflicts=[conf],
                edges_created=[],
            )

        # 3. Incompatible values on overlapping context -> Historical Compatibility vs Overlap vs Replace vs Reject
        # 3a-pre. Historical claim with no established dates -> flag PENDING_VERIFICATION
        if (
            incoming.temporal.is_historical_assertion
            and not incoming.temporal.has_explicit_date
            and incoming.temporal.valid_to is None
        ):
            incoming.status = MemoryStatus.PENDING_VERIFICATION
            incoming.needs_review = True
            incoming.impact_notes.append(
                "Historical claim lacks valid_from / valid_until dates; clarification needed."
            )
            update_memory_confidence(incoming, active_contradictions=1, reference_time=recorded_at)
            self.store.save_memory(incoming)
            self.graph.register_memory(incoming)
            created_edges.append(self.graph.add_edge(incoming.id, f"entity:{claim.subject}", EdgeType.ABOUT))
            created_edges.append(
                self.graph.add_edge(
                    incoming.id,
                    primary.id,
                    EdgeType.COEXISTS_WITH,
                    reason="Historical claim missing date bounds; flagged for verification",
                )
            )
            conf = self._record_conflict(
                incoming.id,
                primary.id,
                DecisionAction.COEXIST,
                "ambiguous_historical_date",
                "Historical claim has no explicit timeframe; flagged as PENDING_VERIFICATION.",
            )
            rationale = "Historical claim could not be placed on the timeline without dates; flagged as PENDING_VERIFICATION."
            self._log_decision("COEXIST", incoming, rationale)
            return IngestResult(
                memory=incoming,
                action=DecisionAction.COEXIST,
                rationale=rationale,
                affected_memories=[primary.id],
                conflicts=[conf],
                edges_created=created_edges,
            )

        # 3-future. Future-effective claim (valid_from is after reference date)
        if is_future:
            return self._resolve_future_claim(
                incoming,
                candidates,
                primary,
                reliability,
                req,
                recorded_at,
            )

        # If only future SCHEDULED candidate(s) exist and incoming is present-day, store incoming as CURRENT ending when scheduled change starts
        if primary.status == MemoryStatus.SCHEDULED and _ensure_utc(incoming.temporal.valid_from) < _ensure_utc(primary.temporal.valid_from):
            overlapping_sched = sorted(
                [
                    m
                    for m in candidates
                    if m.status == MemoryStatus.SCHEDULED
                    and self._context_relation(incoming.context, m.context) == "overlapping"
                    and _ensure_utc(m.temporal.valid_from) > _ensure_utc(incoming.temporal.valid_from)
                ],
                key=lambda m: _ensure_utc(m.temporal.valid_from),
            )
            if overlapping_sched:
                incoming.temporal.valid_to = overlapping_sched[0].temporal.valid_from
            self.store.save_memory(incoming)
            self.graph.register_memory(incoming)
            created_edges.append(self.graph.add_edge(incoming.id, f"entity:{claim.subject}", EdgeType.ABOUT))
            for sched in overlapping_sched:
                created_edges.append(
                    self.graph.add_edge(
                        sched.id,
                        incoming.id,
                        EdgeType.SUPERSEDES,
                        reason=f"Scheduled future update effective {sched.temporal.valid_from.date().isoformat()}",
                    )
                )
            dep_edges, _ = self._wire_dependencies(incoming, req.depends_on)
            created_edges.extend(dep_edges)
            rationale = (
                f"Added current memory valid until scheduled update on "
                f"{overlapping_sched[0].temporal.valid_from.date().isoformat() if overlapping_sched else primary.temporal.valid_from.date().isoformat()}."
            )
            self._log_decision("ACCEPT", incoming, rationale)
            return IngestResult(
                memory=incoming,
                action=DecisionAction.ADD,
                rationale=rationale,
                affected_memories=[s.id for s in overlapping_sched],
                edges_created=created_edges,
            )

        # 3a. Earlier-period claim (incoming.valid_from < primary.valid_from)
        if is_stale_claim(incoming.temporal, primary.temporal):
            is_earlier_period_claim = (
                not incoming.temporal.is_current_assertion
                and (
                    incoming.temporal.is_historical_assertion
                    or has_correction_cue(req.content)
                    or bool(incoming.temporal.temporal_expression)
                    or (
                        incoming.temporal.valid_to is not None
                        and _ensure_utc(incoming.temporal.valid_to) <= _ensure_utc(primary.temporal.valid_from)
                    )
                )
            )
            if is_earlier_period_claim:
                return self._resolve_earlier_period_claim(incoming, primary, reliability, recorded_at)

            # Present-tense claim with stale valid_from and no historical anchor -> reject as stale
            return self._reject_incoming(
                incoming,
                primary,
                conflict_type="stale_temporal_claim",
                rationale=(
                    f"Rejected stale claim (valid_from={incoming.temporal.valid_from.isoformat()}) "
                    f"because newer verified truth {primary.id} (valid_from={primary.temporal.valid_from.isoformat()}) is active."
                ),
            )

        # 3c. Authority / reliability check (untrusted rumors/chat with large gap are rejected; moderate-trust claims enter pending verification)
        authority_gap = primary.confidence - reliability
        if authority_gap >= 0.35 or (reliability < 0.50 and authority_gap >= 0.25):
            return self._reject_incoming(
                incoming,
                primary,
                conflict_type="low_authority_contradiction",
                rationale=(
                    f"Rejected low-reliability claim (source={req.source_type.value}, reliability={reliability:.2f}) "
                    f"contradicting higher-confidence memory {primary.id} (confidence={primary.confidence:.2f})."
                ),
            )

        # 3c-bis. Progressive profile/attribute modification (e.g., "Developer" -> "Senior Developer") -> MODIFY
        if self._is_progressive_modification(claim, primary.claim):
            primary.status = MemoryStatus.HISTORICAL
            primary.temporal.valid_to = incoming.temporal.valid_from
            primary.modified_by = incoming.id
            primary.updated_at = incoming.created_at
            self.store.save_memory(primary)
            self.store.save_memory(incoming)
            self.graph.register_memory(primary)
            self.graph.register_memory(incoming)

            created_edges.append(
                self.graph.add_edge(incoming.id, f"entity:{claim.subject}", EdgeType.ABOUT)
            )
            created_edges.append(
                self.graph.add_edge(
                    incoming.id,
                    primary.id,
                    EdgeType.MODIFIES,
                    reason=f"Modified '{primary.claim.value}' -> '{claim.value}'",
                )
            )
            conf = self._record_conflict(
                incoming.id,
                primary.id,
                DecisionAction.MODIFY,
                "progressive_modification",
                f"Modified '{primary.content}' to '{incoming.content}' while retaining historical record.",
                confidence_delta=round(incoming.confidence - primary.confidence, 4),
            )
            rationale = f"Modified existing memory {primary.id} ('{primary.claim.value}' -> '{claim.value}'); previous state retained historically."
            self._log_decision("MODIFY", incoming, rationale)
            return IngestResult(
                memory=incoming,
                action=DecisionAction.MODIFY,
                rationale=rationale,
                affected_memories=[primary.id],
                conflicts=[conf],
                edges_created=created_edges,
            )

        # 3d. Valid replacement (explicit transition cue, clearly higher authority override, or resolving disputed/pending claims)
        should_replace = (
            claim.is_transition
            or (reliability - primary.confidence >= 0.15)
            or primary.status in (MemoryStatus.DISPUTED, MemoryStatus.PENDING_VERIFICATION)
        )

        if should_replace:
            overlapping_peers = [
                m for m in candidates if self._context_relation(incoming.context, m.context) == "overlapping"
            ]
            self.store.save_memory(incoming)
            self.graph.register_memory(incoming)
            created_edges.append(
                self.graph.add_edge(incoming.id, f"entity:{claim.subject}", EdgeType.ABOUT)
            )

            for old_mem in overlapping_peers:
                old_mem.status = MemoryStatus.HISTORICAL
                old_mem.temporal.valid_to = incoming.temporal.valid_from
                old_mem.superseded_by = incoming.id
                old_mem.updated_at = incoming.created_at
                self.store.save_memory(old_mem)
                self.graph.register_memory(old_mem)
                affected_ids.append(old_mem.id)

                created_edges.append(
                    self.graph.add_edge(
                        incoming.id,
                        old_mem.id,
                        EdgeType.SUPERSEDES,
                        reason=f"Replaced '{old_mem.claim.value}' with '{claim.value}'",
                    )
                )
                created_edges.append(
                    self.graph.add_edge(
                        incoming.id,
                        old_mem.id,
                        EdgeType.CONTRADICTS,
                        reason="Resolved contradiction via temporal replacement",
                        metadata={"resolved": True},
                    )
                )

                # Propagate dependency impact
                dep_edges, dep_ids = self._propagate_dependency_impact(incoming, old_mem)
                created_edges.extend(dep_edges)
                for did in dep_ids:
                    if did not in impacted_ids:
                        impacted_ids.append(did)

                conflicts.append(
                    self._record_conflict(
                        incoming.id,
                        old_mem.id,
                        DecisionAction.REPLACE,
                        "temporal_supersession",
                        f"Superseded '{old_mem.content}' -> marked historical (valid_to={incoming.temporal.valid_from.isoformat()}).",
                        impacted_memory_ids=dep_ids,
                    )
                )

            dep_edges, dep_warnings = self._wire_dependencies(incoming, req.depends_on)
            created_edges.extend(dep_edges)
            if dep_warnings:
                incoming.needs_review = True
                incoming.impact_notes.extend(dep_warnings)
                self.store.save_memory(incoming)

            rationale = (
                f"Replaced {len(affected_ids)} prior memory(s) ({', '.join(affected_ids)}) as historical; "
                f"'{incoming.content}' is now currently valid."
                + (f" Impacted {len(impacted_ids)} dependent memory(s)." if impacted_ids else "")
            )
            self._log_decision("REPLACE", incoming, rationale)
            return IngestResult(
                memory=incoming,
                action=DecisionAction.REPLACE,
                rationale=rationale,
                affected_memories=affected_ids,
                conflicts=conflicts,
                impacted_dependents=impacted_ids,
                edges_created=created_edges,
            )

        # 3e. Contradictory claim without clear transition or authority win -> Pending Verification or Disputed
        if (
            primary.verification_status in (VerificationStatus.VERIFIED, VerificationStatus.CORROBORATED)
            and primary.confidence > reliability
        ):
            incoming.status = MemoryStatus.PENDING_VERIFICATION
            incoming.needs_review = True
            incoming.impact_notes.append(
                f"Contradicts established memory {primary.id} ('{primary.content}'); flagged for verification."
            )
            update_memory_confidence(incoming, active_contradictions=1, reference_time=recorded_at)
            self.store.save_memory(incoming)
            self.graph.register_memory(incoming)

            created_edges.append(
                self.graph.add_edge(incoming.id, f"entity:{claim.subject}", EdgeType.ABOUT)
            )
            created_edges.append(
                self.graph.add_edge(
                    incoming.id,
                    primary.id,
                    EdgeType.CONTRADICTS,
                    reason="Contradiction flagged as pending verification; existing memory preserved",
                    metadata={"resolved": False},
                )
            )
            created_edges.append(
                self.graph.add_edge(
                    incoming.id,
                    primary.id,
                    EdgeType.COEXISTS_WITH,
                    reason="Pending verification alongside active verified memory",
                )
            )
            conf = self._record_conflict(
                incoming.id,
                primary.id,
                DecisionAction.COEXIST,
                "pending_verification",
                f"Contradiction detected against verified memory {primary.id}; preserved existing memory and flagged incoming claim as PENDING_VERIFICATION.",
            )
            rationale = f"Flagged incoming claim as PENDING_VERIFICATION without overwriting existing memory {primary.id}."
            self._log_decision("COEXIST", incoming, rationale)
            return IngestResult(
                memory=incoming,
                action=DecisionAction.COEXIST,
                rationale=rationale,
                affected_memories=[primary.id],
                conflicts=[conf],
                edges_created=created_edges,
            )

        # Comparable reliability peer conflict -> COEXIST as DISPUTED
        incoming.status = MemoryStatus.DISPUTED
        incoming.needs_review = True
        primary.status = MemoryStatus.DISPUTED
        primary.needs_review = True
        update_memory_confidence(incoming, active_contradictions=1, reference_time=recorded_at)
        update_memory_confidence(primary, active_contradictions=1, reference_time=recorded_at)

        self.store.save_memory(primary)
        self.store.save_memory(incoming)
        self.graph.register_memory(primary)
        self.graph.register_memory(incoming)

        created_edges.append(
            self.graph.add_edge(incoming.id, f"entity:{claim.subject}", EdgeType.ABOUT)
        )
        created_edges.append(
            self.graph.add_edge(
                incoming.id,
                primary.id,
                EdgeType.CONTRADICTS,
                reason="Comparable reliability contradiction; kept as disputed",
                metadata={"resolved": False},
            )
        )
        created_edges.append(
            self.graph.add_edge(
                incoming.id,
                primary.id,
                EdgeType.COEXISTS_WITH,
                reason="Disputed coexistence pending authoritative resolution",
            )
        )
        conf = self._record_conflict(
            incoming.id,
            primary.id,
            DecisionAction.COEXIST,
            "disputed_conflict",
            f"Comparable source reliability ({reliability:.2f} vs {primary.confidence:.2f}); both kept as DISPUTED.",
        )
        rationale = f"Kept both claims as DISPUTED due to comparable reliability ({reliability:.2f} vs {primary.confidence:.2f}) without clear transition."
        self._log_decision("COEXIST", incoming, rationale)
        return IngestResult(
            memory=incoming,
            action=DecisionAction.COEXIST,
            rationale=rationale,
            affected_memories=[primary.id],
            conflicts=[conf],
            edges_created=created_edges,
        )

    def _check_plausibility_with_note(
        self,
        incoming: MemoryNode,
        evidence: Optional[str],
        is_planned: bool = False,
    ) -> tuple[Optional[tuple[Optional[MemoryNode], str]], str]:
        """Validate technology versions via TechRegistry (endoflife.date + seed) and jump guards."""
        is_release_claim = bool(
            re.search(r"\b(?:officially\s+released|official\s+release|is\s+released)\b", incoming.content, flags=re.I)
        )
        # Never block non-runtime factual statements (e.g. ports, timeouts, counts) on plausibility
        if not incoming.claim.attribute.startswith("runtime:") and not is_release_claim:
            return None, "Non-runtime claim (no TechRegistry check required)"

        checked_products = (
            ("python", ["python", "python3", "py", "cpython"]),
            ("postgresql", ["postgresql", "postgres", r"postgre\s*sql"]),
            ("node.js", [r"node\.?js", "node"]),
            ("go", ["go", "golang"]),
            ("java", ["java"]),
            ("redis", ["redis"]),
            ("react", ["react"]),
            ("django", ["django"]),
            ("typescript", ["typescript"]),
            ("kubernetes", ["kubernetes", "k8s"]),
            ("kafka", ["kafka"]),
            ("ubuntu", ["ubuntu"]),
        )

        matched_known = False
        tech_summary = "Unverified custom stack (no release entry)"
        for canon_prod, aliases in checked_products:
            joined = "|".join(aliases)
            m = re.search(rf"\b(?:{joined})\s+v?(\d+(?:\.\d+)?)\b", incoming.content, flags=re.I)
            if not m:
                continue
            ver_str = m.group(1)
            major = int(ver_str.split(".")[0])
            # Ignore likely TCP/UDP ports (e.g., "Node 3000", "Redis 6379") when no minor dot exists
            if "." not in ver_str and major >= 1000:
                continue

            matched_known = True
            anchor = self._find_runtime_anchor(f"runtime:{canon_prod}")
            reg = self.registry.check_version(
                canon_prod,
                ver_str,
                event_time=incoming.temporal.valid_from,
                is_planned=is_planned,
            )
            tech_summary = reg.message

            if reg.status == "temporal_impossibility":
                return (anchor, reg.message), reg.message

            if reg.status == "future_version_not_released" and (anchor is not None or is_release_claim):
                return (anchor, f"Blocked implausible claim: {reg.message}"), reg.message

            if reg.status == "eol_warning" and reg.message not in incoming.impact_notes:
                incoming.impact_notes.append(reg.message)

        # Relative version-jump guard for technologies not in TechRegistry (requires an existing anchor!)
        if not matched_known and incoming.claim.attribute.startswith("runtime:") and not (evidence and evidence.strip()):
            inc_ver = self._parse_ver_pair(incoming.claim.value)
            if inc_ver:
                anchor = self._find_runtime_anchor(incoming.claim.attribute)
                if anchor is not None:
                    ext_ver = self._parse_ver_pair(anchor.claim.value)
                    if ext_ver and (
                        inc_ver[0] > ext_ver[0] + 2
                        or (inc_ver[0] == ext_ver[0] and inc_ver[1] - ext_ver[1] >= 4)
                    ):
                        msg = (
                            f"Blocked implausible version jump ({anchor.claim.value} -> {incoming.claim.value}) "
                            f"from a single source with no supporting evidence."
                        )
                        return (anchor, msg), msg
        return None, tech_summary

    def _finalize_decision_metadata(
        self,
        res: IngestResult,
        tech_note: str,
        recorded_at: datetime,
        tense: str,
    ) -> IngestResult:
        """Populate standardized verdict badge, 4-step gatekeeper checklist, and persistent status_reason."""
        mem = res.memory
        reason_text = mem.rejected_reason or res.rationale
        mem.status_reason = reason_text
        self.store.save_memory(mem)
        self.graph.register_memory(mem)

        # Also keep status_reason updated on affected memories (e.g. DISPUTED or HISTORICAL peers)
        for aid in res.affected_memories:
            peer = self.store.get_memory(aid)
            if peer is not None and (
                peer.status in (MemoryStatus.DISPUTED, MemoryStatus.PENDING_VERIFICATION, MemoryStatus.HISTORICAL)
                and not peer.status_reason
            ):
                peer.status_reason = res.rationale
                self.store.save_memory(peer)
                self.graph.register_memory(peer)

        if mem.status == MemoryStatus.SCHEDULED:
            verdict = "SCHEDULED"
        elif res.action == DecisionAction.ADD:
            verdict = "ACCEPTED"
        elif res.action == DecisionAction.REPLACE:
            verdict = "REPLACED"
        elif res.action == DecisionAction.MODIFY:
            verdict = "MODIFIED"
        elif res.action == DecisionAction.REJECT:
            verdict = "REJECTED"
        else:
            verdict = (
                "DISPUTED"
                if mem.status in (MemoryStatus.DISPUTED, MemoryStatus.PENDING_VERIFICATION)
                else "COEXISTS"
            )

        rr_low = (mem.rejected_reason or "").lower()
        date_failed = "future-dated" in rr_low or "stale claim" in rr_low or "lacks valid_from" in rr_low
        tech_failed = any(k in rr_low for k in ("does not exist", "temporal impossibility", "implausible"))
        trust_failed = "low-reliability" in rr_low or "low reliability" in rr_low

        src = mem.provenance[0] if mem.provenance else None
        vf_str = mem.temporal.valid_from.date().isoformat()
        rec_str = recorded_at.date().isoformat()
        date_detail = (
            mem.rejected_reason
            if date_failed and mem.rejected_reason
            else (
                f"Planned future date ({vf_str}, tense={tense})"
                if mem.status == MemoryStatus.SCHEDULED
                else f"Valid {tense} date ({vf_str} <= server {rec_str})"
            )
        )
        tech_detail = mem.rejected_reason if (tech_failed and mem.rejected_reason) else tech_note
        trust_detail = (
            mem.rejected_reason
            if (trust_failed and mem.rejected_reason)
            else (
                f"{src.source_id} ({src.source_type.value}, trust {int(round(src.reliability * 100))}%)"
                if src
                else "Verified default source"
            )
        )
        conflict_passed = res.action != DecisionAction.REJECT and mem.status not in (
            MemoryStatus.DISPUTED,
            MemoryStatus.PENDING_VERIFICATION,
        )
        checks = [
            GatekeeperCheck(name="Date", passed=not date_failed, detail=date_detail),
            GatekeeperCheck(name="Tech Registry", passed=not tech_failed, detail=tech_detail),
            GatekeeperCheck(name="Trust", passed=not trust_failed, detail=trust_detail),
            GatekeeperCheck(name="Conflict", passed=conflict_passed, detail=reason_text),
        ]

        res.verdict = verdict
        res.gatekeeper_checks = checks
        return res

    def _find_runtime_anchor(self, attribute: str) -> Optional[MemoryNode]:
        active = self.store.list_memories(statuses={MemoryStatus.CURRENT})
        matches = [m for m in active if m.claim.attribute == attribute]
        if not matches:
            return None
        matches.sort(key=lambda m: m.confidence, reverse=True)
        return matches[0]

    @staticmethod
    def _parse_ver_pair(val: str) -> Optional[tuple[int, int]]:
        m = re.match(r"^(\d+)(?:\.(\d+))?", val.strip())
        if not m:
            return None
        return (int(m.group(1)), int(m.group(2) or 0))

    def _reject_implausible(
        self,
        incoming: MemoryNode,
        anchor: Optional[MemoryNode],
        rationale: str,
        conflict_type: str = "implausible_version_claim",
    ) -> IngestResult:
        incoming.status = MemoryStatus.REJECTED
        incoming.rejected_reason = rationale
        update_memory_confidence(incoming, active_contradictions=1)
        self.store.save_memory(incoming)
        self.graph.register_memory(incoming)

        edges = [self.graph.add_edge(incoming.id, f"entity:{incoming.claim.subject}", EdgeType.ABOUT)]
        target_id = anchor.id if anchor else incoming.id
        if anchor:
            edges.append(
                self.graph.add_edge(
                    incoming.id,
                    anchor.id,
                    EdgeType.REJECTED_BY,
                    reason=rationale,
                )
            )
            edges.append(
                self.graph.add_edge(
                    incoming.id,
                    anchor.id,
                    EdgeType.CONTRADICTS,
                    reason=conflict_type,
                    metadata={"resolved": True, "winner": anchor.id},
                )
            )
        conf = self._record_conflict(
            incoming.id,
            target_id,
            DecisionAction.REJECT,
            conflict_type,
            rationale,
        )
        self._log_decision("REJECT", incoming, rationale)
        return IngestResult(
            memory=incoming,
            action=DecisionAction.REJECT,
            rationale=rationale,
            affected_memories=[anchor.id] if anchor else [],
            conflicts=[conf],
            edges_created=edges,
        )

    def _resolve_earlier_period_claim(
        self,
        incoming: MemoryNode,
        primary: MemoryNode,
        reliability: float,
        recorded_at: object,
    ) -> IngestResult:
        """Evaluate an earlier-period claim against the full entity/attribute timeline for compatibility or overlap."""
        from datetime import datetime, timezone

        inc_start = _ensure_utc(incoming.temporal.valid_from)
        # Collect all existing non-rejected memories on same (subject, attribute, overlapping context)
        timeline_peers = [
            m
            for m in self.store.list_memories(
                statuses={
                    MemoryStatus.CURRENT,
                    MemoryStatus.HISTORICAL,
                    MemoryStatus.DISPUTED,
                    MemoryStatus.PENDING_VERIFICATION,
                }
            )
            if m.id != incoming.id
            and (m.claim.subject == incoming.claim.subject or self._subjects_equivalent(m.claim.subject, incoming.claim.subject))
            and m.claim.attribute == incoming.claim.attribute
            and self._context_relation(incoming.context, m.context) == "overlapping"
        ]

        # Find earliest peer starting strictly after inc_start to bound open-ended earlier claims
        later_peers = sorted(
            [m for m in timeline_peers if _ensure_utc(m.temporal.valid_from) > inc_start],
            key=lambda m: _ensure_utc(m.temporal.valid_from),
        )
        next_mem = later_peers[0] if later_peers else primary
        inferred_end = _ensure_utc(next_mem.temporal.valid_from)
        inc_end = _ensure_utc(incoming.temporal.valid_to) if incoming.temporal.valid_to is not None else inferred_end

        # Check for genuine interval overlap with any existing memory holding a different value
        overlap_mem: Optional[MemoryNode] = None
        for peer in timeline_peers:
            if self._is_same_claim_value(incoming.claim, peer.claim):
                continue
            p_start = _ensure_utc(peer.temporal.valid_from)
            p_end = _ensure_utc(peer.temporal.valid_to) if peer.temporal.valid_to is not None else datetime.max.replace(tzinfo=timezone.utc)
            if inc_start < p_end and p_start < inc_end:
                # Special exception: explicit correction inserting a slice prior to primary while splitting an older open-ended slice
                if has_correction_cue(incoming.content) and peer.status == MemoryStatus.HISTORICAL and p_start < inc_start:
                    continue
                overlap_mem = peer
                break

        if overlap_mem is not None:
            if overlap_mem.confidence - reliability >= 0.35:
                return self._reject_incoming(
                    incoming,
                    overlap_mem,
                    conflict_type="historical_overlap_rejected",
                    rationale=(
                        f"Rejected low-reliability historical claim overlapping existing memory {overlap_mem.id} "
                        f"('{overlap_mem.content}')."
                    ),
                )
            # Flag genuine historical overlap as PENDING_VERIFICATION without overwriting current truth
            if incoming.temporal.valid_to is None:
                incoming.temporal.valid_to = inferred_end
            incoming.status = MemoryStatus.PENDING_VERIFICATION
            incoming.needs_review = True
            incoming.impact_notes.append(
                f"Overlaps existing memory {overlap_mem.id} ('{overlap_mem.content}') for [{inc_start.date()} -> {inc_end.date()}]."
            )
            update_memory_confidence(incoming, active_contradictions=1, reference_time=recorded_at)
            self.store.save_memory(incoming)
            self.graph.register_memory(incoming)
            edges = [
                self.graph.add_edge(incoming.id, f"entity:{incoming.claim.subject}", EdgeType.ABOUT),
                self.graph.add_edge(
                    incoming.id,
                    overlap_mem.id,
                    EdgeType.CONTRADICTS,
                    reason="Historical interval overlaps existing memory with different value",
                    metadata={"resolved": False},
                ),
                self.graph.add_edge(
                    incoming.id,
                    overlap_mem.id,
                    EdgeType.COEXISTS_WITH,
                    reason="Overlapping historical claim pending verification",
                ),
            ]
            conf = self._record_conflict(
                incoming.id,
                overlap_mem.id,
                DecisionAction.COEXIST,
                "historical_overlap_conflict",
                f"Earlier claim overlaps '{overlap_mem.content}' during [{inc_start.date()} -> {inc_end.date()}]; flagged PENDING_VERIFICATION.",
            )
            rationale = f"Detected timeline overlap with '{overlap_mem.content}'; preserved existing truth and flagged incoming claim as PENDING_VERIFICATION."
            self._log_decision("COEXIST", incoming, rationale)
            return IngestResult(
                memory=incoming,
                action=DecisionAction.COEXIST,
                rationale=rationale,
                affected_memories=[overlap_mem.id],
                conflicts=[conf],
                edges_created=edges,
            )

        # Compatible with timeline! Store as HISTORICAL with valid_to bounded by next_mem.valid_from
        if incoming.temporal.valid_to is None:
            incoming.temporal.valid_to = inferred_end
        incoming.status = MemoryStatus.HISTORICAL
        incoming.superseded_by = next_mem.id
        self.store.save_memory(incoming)
        self.graph.register_memory(incoming)

        # If correcting a historical slice inside an older historical record, close that older record at inc_start
        for hist in timeline_peers:
            if (
                hist.status == MemoryStatus.HISTORICAL
                and hist.superseded_by == next_mem.id
                and _ensure_utc(hist.temporal.valid_from) < inc_start
                and (hist.temporal.valid_to is None or _ensure_utc(hist.temporal.valid_to) > inc_start)
            ):
                hist.temporal.valid_to = inc_start
                hist.superseded_by = incoming.id
                hist.updated_at = recorded_at
                self.store.save_memory(hist)
                self.graph.register_memory(hist)

        edges = [
            self.graph.add_edge(incoming.id, f"entity:{incoming.claim.subject}", EdgeType.ABOUT),
            self.graph.add_edge(
                next_mem.id,
                incoming.id,
                EdgeType.SUPERSEDES,
                reason="Compatible historical claim superseded by later memory",
            ),
        ]
        conf = self._record_conflict(
            incoming.id,
            next_mem.id,
            DecisionAction.ADD,
            "historical_backfill",
            f"Accepted compatible historical claim [{inc_start.date()} -> {incoming.temporal.valid_to.date()}] while preserving '{next_mem.content}'.",
        )
        rationale = (
            f"Stored compatible historical memory ({inc_start.date()} -> {incoming.temporal.valid_to.date()}) "
            f"while preserving '{next_mem.content}' as current."
        )
        self._log_decision("ACCEPT", incoming, rationale)
        return IngestResult(
            memory=incoming,
            action=DecisionAction.ADD,
            rationale=rationale,
            affected_memories=[next_mem.id],
            conflicts=[conf],
            edges_created=edges,
        )

    def _resolve_future_claim(
        self,
        incoming: MemoryNode,
        candidates: list[MemoryNode],
        primary: MemoryNode,
        reliability: float,
        req: MemoryIngestRequest,
        recorded_at: datetime,
    ) -> IngestResult:
        """Handle a claim whose valid_from is in the future without prematurely ending current truth."""
        authority_gap = primary.confidence - reliability
        if authority_gap >= 0.35 or (reliability < 0.50 and authority_gap >= 0.25):
            return self._reject_incoming(
                incoming,
                primary,
                conflict_type="low_authority_contradiction",
                rationale=(
                    f"Rejected low-reliability future claim (source={req.source_type.value}, reliability={reliability:.2f}) "
                    f"contradicting higher-confidence memory {primary.id} (confidence={primary.confidence:.2f})."
                ),
            )

        inc_vf = _ensure_utc(incoming.temporal.valid_from)
        vf_str = inc_vf.date().isoformat()
        overlapping = [
            m for m in candidates if self._context_relation(incoming.context, m.context) == "overlapping"
        ]
        sched_peers = [m for m in overlapping if m.status == MemoryStatus.SCHEDULED]
        curr_peers = [m for m in overlapping if m.status == MemoryStatus.CURRENT]

        # Check conflict against any already-scheduled claim around the same future date
        same_window_sched = next(
            (m for m in sched_peers if abs((_ensure_utc(m.temporal.valid_from) - inc_vf).total_seconds()) <= 86400 * 7),
            None,
        )
        if same_window_sched is not None:
            can_replace_sched = (
                incoming.claim.is_transition
                or (reliability - same_window_sched.confidence >= 0.15)
                or same_window_sched.status in (MemoryStatus.DISPUTED, MemoryStatus.PENDING_VERIFICATION)
            )
            if not can_replace_sched:
                incoming.status = MemoryStatus.DISPUTED
                same_window_sched.status = MemoryStatus.DISPUTED
                incoming.needs_review = True
                same_window_sched.needs_review = True
                update_memory_confidence(incoming, active_contradictions=1, reference_time=recorded_at)
                update_memory_confidence(same_window_sched, active_contradictions=1, reference_time=recorded_at)
                self.store.save_memory(incoming)
                self.store.save_memory(same_window_sched)
                self.graph.register_memory(incoming)
                self.graph.register_memory(same_window_sched)
                edges = [
                    self.graph.add_edge(incoming.id, f"entity:{incoming.claim.subject}", EdgeType.ABOUT),
                    self.graph.add_edge(incoming.id, same_window_sched.id, EdgeType.COEXISTS_WITH, reason="Conflicting scheduled future reports"),
                ]
                conf = self._record_conflict(
                    incoming.id,
                    same_window_sched.id,
                    DecisionAction.COEXIST,
                    "disputed_future_claim",
                    f"Disputed scheduled change for {vf_str} due to comparable source reliability.",
                )
                rationale = f"Conflicting scheduled future claims for {vf_str} flagged as DISPUTED."
                self._log_decision("COEXIST", incoming, rationale)
                return IngestResult(
                    memory=incoming,
                    action=DecisionAction.COEXIST,
                    rationale=rationale,
                    affected_memories=[same_window_sched.id],
                    conflicts=[conf],
                    edges_created=edges,
                )

        # Preserve earliest strictly later scheduled transition boundary
        later_sched = sorted(
            [m for m in sched_peers if m is not same_window_sched and _ensure_utc(m.temporal.valid_from) > inc_vf],
            key=lambda m: _ensure_utc(m.temporal.valid_from),
        )
        if later_sched and incoming.temporal.valid_to is None:
            incoming.temporal.valid_to = later_sched[0].temporal.valid_from

        incoming.status = MemoryStatus.SCHEDULED
        self.store.save_memory(incoming)
        self.graph.register_memory(incoming)
        created_edges: list[GraphEdge] = [
            self.graph.add_edge(incoming.id, f"entity:{incoming.claim.subject}", EdgeType.ABOUT)
        ]
        conflicts: list[ConflictRecord] = []
        affected_ids: list[str] = []

        # Replace overlapping same-date scheduled claim if present
        if same_window_sched is not None:
            same_window_sched.status = MemoryStatus.HISTORICAL
            same_window_sched.temporal.valid_to = incoming.temporal.valid_from
            same_window_sched.superseded_by = incoming.id
            same_window_sched.updated_at = recorded_at
            self.store.save_memory(same_window_sched)
            self.graph.register_memory(same_window_sched)
            affected_ids.append(same_window_sched.id)
            created_edges.append(
                self.graph.add_edge(
                    incoming.id,
                    same_window_sched.id,
                    EdgeType.SUPERSEDES,
                    reason=f"Updated scheduled plan for {vf_str}",
                )
            )
            conflicts.append(
                self._record_conflict(
                    incoming.id,
                    same_window_sched.id,
                    DecisionAction.REPLACE,
                    "scheduled_plan_update",
                    f"Replaced prior scheduled plan '{same_window_sched.content}' for {vf_str}.",
                )
            )

        # Bound earlier scheduled plans cleanly without touching their SCHEDULED status
        for prev_sched in sched_peers:
            if prev_sched is same_window_sched or _ensure_utc(prev_sched.temporal.valid_from) >= inc_vf:
                continue
            if prev_sched.temporal.valid_to is None or inc_vf < _ensure_utc(prev_sched.temporal.valid_to):
                prev_sched.temporal.valid_to = incoming.temporal.valid_from
                prev_sched.superseded_by = incoming.id
                prev_sched.updated_at = recorded_at
                self.store.save_memory(prev_sched)
                self.graph.register_memory(prev_sched)
                affected_ids.append(prev_sched.id)
                created_edges.append(
                    self.graph.add_edge(
                        incoming.id,
                        prev_sched.id,
                        EdgeType.SUPERSEDES,
                        reason=f"Scheduled follow-up change effective {vf_str}",
                    )
                )

        # Keep CURRENT memories active right now, merely bounding their valid_to at the future effective date
        for curr in curr_peers:
            if curr.temporal.valid_to is None or inc_vf < _ensure_utc(curr.temporal.valid_to):
                curr.temporal.valid_to = incoming.temporal.valid_from
                curr.updated_at = recorded_at
                self.store.save_memory(curr)
                self.graph.register_memory(curr)
            affected_ids.append(curr.id)
            created_edges.append(
                self.graph.add_edge(
                    incoming.id,
                    curr.id,
                    EdgeType.SUPERSEDES,
                    reason=f"Scheduled to replace on {vf_str}",
                )
            )
            conflicts.append(
                self._record_conflict(
                    incoming.id,
                    curr.id,
                    DecisionAction.REPLACE,
                    "scheduled_future_update",
                    f"Scheduled future update '{incoming.content}' (effective {vf_str}); current truth '{curr.content}' remains active until then.",
                )
            )

        dep_edges, _ = self._wire_dependencies(incoming, req.depends_on)
        created_edges.extend(dep_edges)
        if curr_peers:
            rationale = f"Scheduled for {vf_str}; current {curr_peers[0].claim.value} unchanged."
        else:
            rationale = f"Scheduled for {vf_str}; no current value exists yet."
        self._log_decision("SCHEDULED", incoming, rationale)
        return IngestResult(
            memory=incoming,
            action=DecisionAction.REPLACE if curr_peers else DecisionAction.ADD,
            rationale=rationale,
            affected_memories=affected_ids,
            conflicts=conflicts,
            edges_created=created_edges,
        )

    def _reject_incoming(
        self,
        incoming: MemoryNode,
        authoritative: MemoryNode,
        conflict_type: str,
        rationale: str,
    ) -> IngestResult:
        incoming.status = MemoryStatus.REJECTED
        incoming.rejected_reason = rationale
        update_memory_confidence(incoming, active_contradictions=1)
        self.store.save_memory(incoming)
        self.graph.register_memory(incoming)

        edges = [
            self.graph.add_edge(incoming.id, f"entity:{incoming.claim.subject}", EdgeType.ABOUT),
            self.graph.add_edge(
                incoming.id,
                authoritative.id,
                EdgeType.REJECTED_BY,
                reason=rationale,
            ),
            self.graph.add_edge(
                incoming.id,
                authoritative.id,
                EdgeType.CONTRADICTS,
                reason=conflict_type,
                metadata={"resolved": True, "winner": authoritative.id},
            ),
        ]
        conf = self._record_conflict(
            incoming.id,
            authoritative.id,
            DecisionAction.REJECT,
            conflict_type,
            rationale,
        )
        self._log_decision("REJECT", incoming, rationale)
        return IngestResult(
            memory=incoming,
            action=DecisionAction.REJECT,
            rationale=rationale,
            affected_memories=[authoritative.id],
            conflicts=[conf],
            edges_created=edges,
        )

    def _find_candidates(self, incoming: MemoryNode) -> list[MemoryNode]:
        active = self.store.list_memories(
            statuses={
                MemoryStatus.CURRENT,
                MemoryStatus.SCHEDULED,
                MemoryStatus.DISPUTED,
                MemoryStatus.PENDING_VERIFICATION,
            }
        )
        matches: list[MemoryNode] = []
        inc = incoming.claim

        for mem in active:
            if mem.id == incoming.id:
                continue
            ext = mem.claim
            if inc.subject == ext.subject and inc.attribute == ext.attribute:
                # Special case: dependency claims on different targets shouldn't collide as contradictions
                if inc.attribute == "depends_on" and inc.value != ext.value:
                    continue
                matches.append(mem)
                continue

            # Fuzzy match only for genuine typos in long names, never distinct entity IDs (e.g. Server A vs Server B)
            if self._subjects_equivalent(inc.subject, ext.subject) and inc.attribute == ext.attribute:
                if inc.attribute == "depends_on" and inc.value != ext.value:
                    continue
                matches.append(mem)
        return matches

    @staticmethod
    def _subjects_equivalent(a: str, b: str) -> bool:
        if a == b:
            return True
        if min(len(a), len(b)) < 8:
            return False
        toks_a, toks_b = a.split(), b.split()
        if len(toks_a) != len(toks_b):
            return False
        diffs = [(ta, tb) for ta, tb in zip(toks_a, toks_b) if ta != tb]
        if len(diffs) > 1:
            return False
        ta, tb = diffs[0]
        # Distinct short identifier tokens (e.g. "server a" vs "server b", "node 1" vs "node 2")
        if len(ta) <= 3 or len(tb) <= 3 or any(c.isdigit() for c in ta + tb):
            return False
        return SequenceMatcher(None, ta, tb).ratio() >= 0.85

    @staticmethod
    def _context_relation(ctx_a: dict[str, str], ctx_b: dict[str, str]) -> str:
        """Return 'overlapping', 'disjoint', or 'specialized'."""
        if ctx_a == ctx_b:
            return "overlapping"
        shared_keys = set(ctx_a.keys()) & set(ctx_b.keys())
        for k in shared_keys:
            if ctx_a[k] != ctx_b[k]:
                return "disjoint"
        if set(ctx_a.keys()) != set(ctx_b.keys()):
            return "specialized"
        return "overlapping"

    @staticmethod
    def _is_same_claim_value(a: StructuredClaim, b: StructuredClaim) -> bool:
        return a.value == b.value and a.polarity == b.polarity

    @staticmethod
    def _is_progressive_modification(new_claim: StructuredClaim, old_claim: StructuredClaim) -> bool:
        """Return True for progressive attribute modifications like 'Developer' -> 'Senior Developer'."""
        if new_claim.attribute.startswith("runtime:"):
            return False
        if new_claim.polarity != old_claim.polarity:
            return False
        if old_claim.value in new_claim.value and old_claim.value != new_claim.value:
            return True
        if new_claim.attribute in {"job_title", "title", "role", "level"} and new_claim.is_transition:
            return True
        return False

    @staticmethod
    def _adds_refinement(
        new_claim: StructuredClaim,
        old_claim: StructuredClaim,
        new_text: str,
        old_text: str,
    ) -> bool:
        if new_claim.qualifiers and new_claim.qualifiers != old_claim.qualifiers:
            # Adding or updating qualifiers without changing core value
            if not set(new_claim.qualifiers.items()).issubset(set(old_claim.qualifiers.items())):
                return True
        # Check if new_text meaningfully extends old_text
        if len(new_text) > len(old_text) + 12 and old_claim.value in new_text.lower():
            return True
        return False

    def _wire_dependencies(
        self,
        mem: MemoryNode,
        explicit_ids: list[str],
    ) -> tuple[list[GraphEdge], list[str]]:
        edges: list[GraphEdge] = []
        warnings: list[str] = []
        linked_targets: set[str] = set()

        for dep_id in explicit_ids:
            target = self.store.get_memory(dep_id)
            if target and dep_id not in linked_targets:
                linked_targets.add(dep_id)
                edges.append(
                    self.graph.add_edge(
                        mem.id,
                        dep_id,
                        EdgeType.DEPENDS_ON,
                        reason="Explicit dependency",
                    )
                )
                if target.status == MemoryStatus.HISTORICAL:
                    warnings.append(
                        f"Depends on historical memory {target.id} ('{target.content}'), superseded by {target.superseded_by}."
                    )

        # Infer dependency edges from natural language dependency_targets
        if mem.claim.dependency_targets:
            all_memories = self.store.list_memories(statuses={MemoryStatus.CURRENT, MemoryStatus.HISTORICAL})
            # Prefer CURRENT matches, fall back to HISTORICAL (and flag warning!)
            for target_phrase in mem.claim.dependency_targets:
                best_current: Optional[MemoryNode] = None
                best_hist: Optional[MemoryNode] = None
                for cand in all_memories:
                    if cand.id == mem.id or cand.id in linked_targets:
                        continue
                    if cand.claim.subject == target_phrase or (
                        target_phrase in cand.content.lower() and cand.claim.subject in mem.content.lower()
                    ):
                        # Check if a version/value token in dependency phrase matches cand
                        if cand.claim.value in mem.content.lower() or cand.claim.attribute == "runtime:python" and cand.claim.value in mem.content.lower():
                            if cand.status == MemoryStatus.CURRENT:
                                best_current = cand
                            else:
                                best_hist = cand
                        elif cand.status == MemoryStatus.CURRENT and best_current is None:
                            best_current = cand

                chosen = best_current or best_hist
                if chosen and chosen.id not in linked_targets:
                    linked_targets.add(chosen.id)
                    edges.append(
                        self.graph.add_edge(
                            mem.id,
                            chosen.id,
                            EdgeType.DEPENDS_ON,
                            reason=f"Inferred dependency on '{target_phrase}'",
                        )
                    )
                    if chosen.status == MemoryStatus.HISTORICAL:
                        warnings.append(
                            f"Dependency '{chosen.content}' is already historical (superseded by {chosen.superseded_by})."
                        )

        return edges, warnings

    def _propagate_dependency_impact(
        self,
        new_mem: MemoryNode,
        old_mem: MemoryNode,
    ) -> tuple[list[GraphEdge], list[str]]:
        edges: list[GraphEdge] = []
        impacted_ids: list[str] = []
        dependents = self.graph.get_dependents(old_mem.id)

        # Also catch any CURRENT dependency memory whose content explicitly references old_mem.subject + old_mem.claim.value
        for cand in self.store.list_memories(statuses={MemoryStatus.CURRENT}):
            if cand.id in {new_mem.id, old_mem.id}:
                continue
            if any(d.id == cand.id for d in dependents):
                continue
            if (
                old_mem.claim.subject in cand.claim.dependency_targets
                and re.search(rf"\b{re.escape(old_mem.claim.value)}\b", cand.content, flags=re.I)
            ):
                dependents.append(cand)

        for dep in dependents:
            note = (
                f"Upstream dependency '{old_mem.content}' ({old_mem.id}) was superseded by "
                f"'{new_mem.content}' ({new_mem.id})."
            )
            dep.needs_review = True
            if note not in dep.impact_notes:
                dep.impact_notes.append(note)
            self.store.save_memory(dep)
            self.graph.register_memory(dep)
            edges.append(
                self.graph.add_edge(
                    new_mem.id,
                    dep.id,
                    EdgeType.IMPACTS,
                    reason=note,
                )
            )
            impacted_ids.append(dep.id)

        return edges, impacted_ids

    @staticmethod
    def _log_decision(decision_label: str, memory: MemoryNode, rationale: str) -> None:
        logger.info(
            "Decision=%s memory=%s entity='%s' attr='%s' value='%s' status=%s conf=%.2f | %s",
            decision_label,
            memory.id,
            memory.claim.subject,
            memory.claim.attribute,
            memory.claim.value,
            memory.status.value,
            memory.confidence,
            rationale,
        )

    def _record_conflict(
        self,
        incoming_id: str,
        existing_id: str,
        action: DecisionAction,
        conflict_type: str,
        rationale: str,
        confidence_delta: float = 0.0,
        impacted_memory_ids: list[str] | None = None,
    ) -> ConflictRecord:
        record = ConflictRecord(
            incoming_memory_id=incoming_id,
            existing_memory_id=existing_id,
            action=action,
            conflict_type=conflict_type,
            rationale=rationale,
            confidence_delta=confidence_delta,
            impacted_memory_ids=impacted_memory_ids or [],
        )
        self.store.save_conflict(record)
        logger.info(
            "Conflict resolved [%s/%s] incoming=%s existing=%s: %s",
            action.value,
            conflict_type,
            incoming_id,
            existing_id,
            rationale,
        )
        return record

    def _apply_user_trust_penalty(self, source_id: str, base_reliability: float) -> float:
        """Apply dynamic reputation penalty for sources with repeated rejections or policy violations."""
        reports = [r for r in self.get_user_trust_reports() if r.source_id == source_id]
        if not reports:
            return base_reliability
        rep = reports[0]
        if rep.rejected_count >= 2 or rep.future_date_violations >= 2 or rep.fake_version_violations >= 2:
            penalty = min(0.45, 0.12 * rep.rejected_count + 0.05 * rep.disputed_count)
            return max(0.10, round(base_reliability - penalty, 4))
        return base_reliability

    def get_user_trust_reports(self) -> list[UserTrustReport]:
        """Compute dynamic per-source/user trust and violation flags from stored memories."""
        by_src: dict[str, list[MemoryNode]] = {}
        for mem in self.store.list_memories():
            if not mem.provenance:
                continue
            sid = mem.provenance[0].source_id
            by_src.setdefault(sid, []).append(mem)

        reports: list[UserTrustReport] = []
        for sid, mems in sorted(by_src.items()):
            first_prov = mems[0].provenance[0]
            base_rel = resolve_source_reliability(first_prov.source_type)
            total = len(mems)
            curr_cnt = sum(1 for m in mems if m.status == MemoryStatus.CURRENT)
            rej_cnt = sum(1 for m in mems if m.status == MemoryStatus.REJECTED)
            disp_cnt = sum(
                1 for m in mems if m.status in (MemoryStatus.DISPUTED, MemoryStatus.PENDING_VERIFICATION)
            )
            fut_viol = sum(
                1
                for m in mems
                if m.status == MemoryStatus.REJECTED
                and ("future_date_violation" in m.tags or (m.rejected_reason and "Future-dated" in m.rejected_reason))
            )
            fake_viol = sum(
                1
                for m in mems
                if m.status == MemoryStatus.REJECTED
                and (
                    "fake_version_violation" in m.tags
                    or (
                        m.rejected_reason
                        and ("does not exist" in m.rejected_reason or "Temporal impossibility" in m.rejected_reason or "implausible" in m.rejected_reason.lower())
                    )
                )
            )
            penalty = min(0.45, 0.12 * rej_cnt + 0.05 * disp_cnt)
            bonus = min(0.08, 0.02 * curr_cnt) if rej_cnt == 0 else 0.0
            effective = max(0.05, min(0.99, round(base_rel - penalty + bonus, 4)))

            reasons: list[str] = []
            if fut_viol >= 2:
                reasons.append(f"{fut_viol} future-dated claims")
            if fake_viol >= 2:
                reasons.append(f"{fake_viol} implausible version claims")
            if rej_cnt >= 2 and not reasons:
                reasons.append(f"{rej_cnt} rejected submissions")
            flagged = bool(reasons)

            reports.append(
                UserTrustReport(
                    source_id=sid,
                    source_type=first_prov.source_type.value,
                    base_reliability=round(base_rel, 4),
                    effective_trust=effective,
                    total_submissions=total,
                    current_count=curr_cnt,
                    rejected_count=rej_cnt,
                    disputed_count=disp_cnt,
                    future_date_violations=fut_viol,
                    fake_version_violations=fake_viol,
                    flagged=flagged,
                    flag_reason="; ".join(reasons) if reasons else None,
                )
            )
        reports.sort(key=lambda r: (not r.flagged, r.effective_trust))
        return reports

    def resolve_conflict(self, conflict_id: str, resolve_req: ConflictResolveRequest) -> ConflictRecord:
        """Manually resolve a DISPUTED / PENDING_VERIFICATION conflict via admin/human decision."""
        conf = self.store.get_conflict(conflict_id)
        if conf is None:
            raise KeyError(f"Conflict '{conflict_id}' not found")

        inc = self.store.get_memory(conf.incoming_memory_id)
        ext = self.store.get_memory(conf.existing_memory_id)
        now = utc_now()
        res_mode = (resolve_req.resolution or "accept_incoming").lower()
        if resolve_req.winner_memory_id:
            if inc and resolve_req.winner_memory_id == inc.id:
                res_mode = "accept_incoming"
            elif ext and resolve_req.winner_memory_id == ext.id:
                res_mode = "keep_existing"

        if res_mode == "accept_incoming" and inc and ext:
            inc.status = MemoryStatus.SCHEDULED if is_future_effective(inc.temporal, now, inc.content) else MemoryStatus.CURRENT
            inc.needs_review = False
            inc.status_reason = f"[RESOLVED by {resolve_req.resolved_by}] Accepted as current truth."
            inc.updated_at = now
            ext.status = MemoryStatus.HISTORICAL
            ext.temporal.valid_to = inc.temporal.valid_from
            ext.superseded_by = inc.id
            ext.needs_review = False
            ext.status_reason = f"[RESOLVED by {resolve_req.resolved_by}] Superseded by {inc.id}."
            ext.updated_at = now
            update_memory_confidence(inc, active_contradictions=0, reference_time=now)
            update_memory_confidence(ext, active_contradictions=0, reference_time=now)
            self.store.save_memory(inc)
            self.store.save_memory(ext)
            self.graph.add_edge(
                inc.id,
                ext.id,
                EdgeType.SUPERSEDES,
                reason=f"Resolved by {resolve_req.resolved_by}: accepted incoming claim",
            )
            conf.action = DecisionAction.REPLACE
            conf.rationale = f"[RESOLVED by {resolve_req.resolved_by}] Accepted '{inc.content}', marked '{ext.content}' historical."
        elif res_mode == "keep_existing" and inc and ext:
            ext.status = MemoryStatus.CURRENT
            ext.needs_review = False
            ext.status_reason = f"[RESOLVED by {resolve_req.resolved_by}] Kept as current truth."
            ext.updated_at = now
            inc.status = MemoryStatus.REJECTED
            inc.needs_review = False
            inc.rejected_reason = resolve_req.note or f"Rejected during review by {resolve_req.resolved_by} in favor of {ext.id}."
            inc.status_reason = inc.rejected_reason
            inc.updated_at = now
            update_memory_confidence(ext, active_contradictions=0, reference_time=now)
            update_memory_confidence(inc, active_contradictions=1, reference_time=now)
            self.store.save_memory(ext)
            self.store.save_memory(inc)
            self.graph.add_edge(
                inc.id,
                ext.id,
                EdgeType.REJECTED_BY,
                reason=f"Resolved by {resolve_req.resolved_by}: kept existing claim",
            )
            conf.action = DecisionAction.REJECT
            conf.rationale = f"[RESOLVED by {resolve_req.resolved_by}] Kept '{ext.content}', rejected '{inc.content}'."
        else:
            for mem in (inc, ext):
                if mem is not None:
                    mem.needs_review = False
                    if mem.status in (MemoryStatus.DISPUTED, MemoryStatus.PENDING_VERIFICATION):
                        mem.status = MemoryStatus.CURRENT
                    mem.updated_at = now
                    update_memory_confidence(mem, active_contradictions=0, reference_time=now)
                    self.store.save_memory(mem)
            conf.rationale = f"[DISMISSED by {resolve_req.resolved_by}] Cleared review flags."

        if resolve_req.note:
            conf.rationale += f" Note: {resolve_req.note}"
        conf.timestamp = now
        self.store.save_conflict(conf)
        if hasattr(self.store, "save_audit_log"):
            self.store.save_audit_log(
                AuditLogEntry(
                    project_id=conf.project_id,
                    user_id=resolve_req.resolved_by,
                    author_name=resolve_req.resolved_by,
                    memory_id=conf.incoming_memory_id,
                    input_text=f"Resolve conflict {conf.id} ({res_mode})",
                    candidates=[conf.incoming_memory_id, conf.existing_memory_id],
                    decision=conf.action.value,
                    verdict="RESOLVED",
                    reason=conf.rationale,
                    rule_fired=f"manual_resolution_{res_mode}",
                    timestamp=now,
                )
            )
        self.graph.rebuild()
        return conf
