"""Core Pydantic data models for MemoryMesh."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator


def utc_now() -> datetime:
    """Return timezone-aware current UTC datetime."""
    return datetime.now(timezone.utc)


def new_id(prefix: str = "mem") -> str:
    """Generate a compact readable unique identifier."""
    return f"{prefix}_{uuid4().hex[:10]}"


class MemoryStatus(str, Enum):
    """Lifecycle status of a memory node."""

    CURRENT = "current"
    HISTORICAL = "historical"
    SCHEDULED = "scheduled"
    DISPUTED = "disputed"
    PENDING_VERIFICATION = "pending_verification"
    REJECTED = "rejected"


class VerificationStatus(str, Enum):
    """Verification level derived from source authority and corroboration."""

    VERIFIED = "verified"
    CORROBORATED = "corroborated"
    UNVERIFIED = "unverified"
    PENDING_VERIFICATION = "pending_verification"
    DISPUTED = "disputed"
    REJECTED = "rejected"


class DecisionAction(str, Enum):
    """Resolution action chosen by the contradiction engine."""

    ADD = "add"
    REPLACE = "replace"
    MODIFY = "modify"
    COEXIST = "coexist"
    REJECT = "reject"


class SourceType(str, Enum):
    """Categorized provenance source types with default authority weights."""

    ADMIN_OVERRIDE = "admin_override"
    OFFICIAL_OPS_LOG = "official_ops_log"
    CI_CD_PIPELINE = "ci_cd_pipeline"
    DOCUMENTATION = "documentation"
    AUTOMATED_SENSOR = "automated_sensor"
    USER_STATEMENT = "user_statement"
    THIRD_PARTY_API = "third_party_api"
    UNVERIFIED_CHAT = "unverified_chat"
    RUMOR = "rumor"


SOURCE_RELIABILITY_DEFAULTS: dict[SourceType, float] = {
    SourceType.ADMIN_OVERRIDE: 0.98,
    SourceType.OFFICIAL_OPS_LOG: 0.95,
    SourceType.CI_CD_PIPELINE: 0.92,
    SourceType.DOCUMENTATION: 0.85,
    SourceType.AUTOMATED_SENSOR: 0.85,
    SourceType.USER_STATEMENT: 0.72,
    SourceType.THIRD_PARTY_API: 0.65,
    SourceType.UNVERIFIED_CHAT: 0.40,
    SourceType.RUMOR: 0.25,
}


class ProjectRole(str, Enum):
    """4-level organizational hierarchy governing permissions (not factual truth)."""

    L1_EXECUTIVE = "l1_executive"
    L2_MANAGER = "l2_manager"
    L3_EMPLOYEE = "l3_employee"
    L4_INTERN = "l4_intern"


HIERARCHY_METADATA: dict[ProjectRole, dict[str, Any]] = {
    ProjectRole.L1_EXECUTIVE: {
        "tier": "L1",
        "label": "Executive",
        "rank": 1,
        "titles": ["CTO", "CEO", "COO", "Founder"],
        "default_title": "Founder",
    },
    ProjectRole.L2_MANAGER: {
        "tier": "L2",
        "label": "Manager",
        "rank": 2,
        "titles": ["Engineering Manager", "Project Manager", "Team Lead"],
        "default_title": "Engineering Manager",
    },
    ProjectRole.L3_EMPLOYEE: {
        "tier": "L3",
        "label": "Employee",
        "rank": 3,
        "titles": ["Software Developer", "DevOps Engineer", "QA Engineer", "Analyst"],
        "default_title": "Software Developer",
    },
    ProjectRole.L4_INTERN: {
        "tier": "L4",
        "label": "Intern",
        "rank": 4,
        "titles": ["Developer Intern", "QA Intern", "Trainee"],
        "default_title": "Developer Intern",
    },
}


def normalize_project_role(raw: str) -> ProjectRole:
    """Normalize current or legacy role strings into the 4-level hierarchy."""
    legacy_map = {
        "owner": ProjectRole.L1_EXECUTIVE,
        "lead": ProjectRole.L2_MANAGER,
        "member": ProjectRole.L3_EMPLOYEE,
        "viewer": ProjectRole.L4_INTERN,
    }
    low = (raw or "").strip().lower()
    if low in legacy_map:
        return legacy_map[low]
    return ProjectRole(low)


def default_title_for_role(role: ProjectRole, requested_title: Optional[str] = None) -> str:
    """Return a clean job title for a given hierarchy level."""
    meta = HIERARCHY_METADATA[role]
    if requested_title and requested_title.strip():
        return requested_title.strip()
    return str(meta["default_title"])


class EdgeType(str, Enum):
    """Typed directed relationships in the MemoryGraph."""

    SUPERSEDES = "supersedes"
    MODIFIES = "modifies"
    COEXISTS_WITH = "coexists_with"
    CONTRADICTS = "contradicts"
    REJECTED_BY = "rejected_by"
    DEPENDS_ON = "depends_on"
    IMPACTS = "impacts"
    CORROBORATES = "corroborates"
    ABOUT = "about"


class ProvenanceRecord(BaseModel):
    """Source attribution and verification metadata for a claim."""

    source_id: str
    source_type: SourceType = SourceType.USER_STATEMENT
    reliability: float = Field(default=0.72, ge=0.0, le=1.0)
    recorded_at: datetime = Field(default_factory=utc_now)
    evidence: Optional[str] = None
    author: Optional[str] = None
    user_id: Optional[str] = None
    role: Optional[str] = None


class TemporalWindow(BaseModel):
    """Temporal validity interval for a memory."""

    valid_from: datetime = Field(default_factory=utc_now)
    valid_to: Optional[datetime] = None
    temporal_expression: Optional[str] = None
    is_historical_assertion: bool = False
    is_current_assertion: bool = False
    has_explicit_date: bool = True

    @model_validator(mode="after")
    def _validate_range(self) -> "TemporalWindow":
        if self.valid_to is not None and _ensure_utc(self.valid_to) < _ensure_utc(self.valid_from):
            raise ValueError("valid_to cannot be earlier than valid_from")
        return self

    def is_valid_at(self, timestamp: datetime) -> bool:
        """Return True if this window covers the given timestamp."""
        ts = _ensure_utc(timestamp)
        vf = _ensure_utc(self.valid_from)
        if ts < vf:
            return False
        if self.valid_to is not None:
            vt = _ensure_utc(self.valid_to)
            if ts >= vt:
                return False
        return True


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class StructuredClaim(BaseModel):
    """Normalized semantic representation extracted from raw memory text."""

    subject: str
    attribute: str
    value: str
    polarity: bool = True
    qualifiers: dict[str, str] = Field(default_factory=dict)
    is_transition: bool = False
    previous_value: Optional[str] = None
    dependency_targets: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)


class ConfidenceBreakdown(BaseModel):
    """Explainable components of a memory's confidence score."""

    source_reliability: float
    verification_bonus: float = 0.0
    corroboration_bonus: float = 0.0
    recency_factor: float = 1.0
    contradiction_penalty: float = 0.0
    final_score: float = Field(ge=0.0, le=1.0)


class MemoryNode(BaseModel):
    """Primary memory unit stored in the MemoryMesh graph."""

    id: str = Field(default_factory=lambda: new_id("mem"))
    project_id: str = "default"
    content: str
    claim: StructuredClaim
    status: MemoryStatus = MemoryStatus.CURRENT
    verification_status: VerificationStatus = VerificationStatus.UNVERIFIED
    temporal: TemporalWindow = Field(default_factory=TemporalWindow)
    context: dict[str, str] = Field(default_factory=dict)
    provenance: list[ProvenanceRecord] = Field(default_factory=list)
    confidence: float = Field(default=0.72, ge=0.0, le=1.0)
    confidence_breakdown: Optional[ConfidenceBreakdown] = None
    superseded_by: Optional[str] = None
    modified_by: Optional[str] = None
    rejected_reason: Optional[str] = None
    status_reason: Optional[str] = None
    needs_review: bool = False
    impact_notes: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    recorded_at: datetime = Field(default_factory=utc_now)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)

    @property
    def primary_source(self) -> Optional[ProvenanceRecord]:
        return self.provenance[0] if self.provenance else None

    @property
    def valid_from(self) -> datetime:
        return self.temporal.valid_from

    @property
    def valid_until(self) -> Optional[datetime]:
        return self.temporal.valid_to

    @property
    def entity(self) -> str:
        return self.claim.subject

    @property
    def attribute(self) -> str:
        return self.claim.attribute

    @property
    def value(self) -> str:
        return self.claim.value

    @property
    def source(self) -> Optional[str]:
        return self.provenance[0].source_id if self.provenance else None


class GraphEdge(BaseModel):
    """Directed typed edge between two nodes in the MemoryGraph."""

    id: str = Field(default_factory=lambda: new_id("edge"))
    project_id: str = "default"
    source: str
    target: str
    relation: EdgeType
    weight: float = 1.0
    reason: Optional[str] = None
    created_at: datetime = Field(default_factory=utc_now)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ConflictRecord(BaseModel):
    """Audit record describing a detected contradiction or interaction and its resolution."""

    id: str = Field(default_factory=lambda: new_id("conf"))
    project_id: str = "default"
    incoming_memory_id: str
    existing_memory_id: str
    action: DecisionAction
    conflict_type: str
    rationale: str
    confidence_delta: float = 0.0
    impacted_memory_ids: list[str] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=utc_now)


class MemoryIngestRequest(BaseModel):
    """Input payload for ingesting a new memory into MemoryMesh."""

    content: str
    source_id: str = "user:default"
    source_type: SourceType = SourceType.USER_STATEMENT
    user_id: Optional[str] = None
    author: Optional[str] = None
    project_role: Optional[str] = None
    channel: str = "ingest_form"
    reliability: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    valid_from: Optional[datetime] = None
    valid_to: Optional[datetime] = None
    recorded_at: Optional[datetime] = None
    client_timestamp: Optional[datetime] = None
    is_planned: bool = False
    tense: Optional[str] = None  # past | present | planned
    context: dict[str, str] = Field(default_factory=dict)
    depends_on: list[str] = Field(default_factory=list)
    evidence: Optional[str] = None
    tags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_request(self) -> "MemoryIngestRequest":
        if not self.content or not self.content.strip():
            raise ValueError("content must not be empty")
        if self.valid_from is not None and self.valid_to is not None:
            if _ensure_utc(self.valid_to) < _ensure_utc(self.valid_from):
                raise ValueError("valid_to cannot be earlier than valid_from")
        return self


class GatekeeperCheck(BaseModel):
    """Result of an individual deterministic gatekeeper step during ingestion."""

    name: str  # Date | Tech Registry | Trust | Conflict
    passed: bool
    detail: str


class IngestResult(BaseModel):
    """Outcome of ingesting a new memory through the contradiction engine."""

    memory: MemoryNode
    action: DecisionAction
    verdict: str = ""
    rationale: str
    gatekeeper_checks: list[GatekeeperCheck] = Field(default_factory=list)
    affected_memories: list[str] = Field(default_factory=list)
    conflicts: list[ConflictRecord] = Field(default_factory=list)
    impacted_dependents: list[str] = Field(default_factory=list)
    edges_created: list[GraphEdge] = Field(default_factory=list)


class RetrievalQuery(BaseModel):
    """Query specification for context-aware and temporal retrieval."""

    query: str
    context: dict[str, str] = Field(default_factory=dict)
    as_of: Optional[datetime] = None
    include_historical: bool = False
    include_scheduled: bool = False
    include_disputed: bool = True
    include_rejected: bool = False
    min_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    top_k: int = Field(default=5, ge=1, le=50)
    subject_filter: Optional[str] = None


class RetrievedMemory(BaseModel):
    """A memory returned by retrieval along with scoring and conflict context."""

    memory: MemoryNode
    relevance_score: float
    context_match_score: float
    combined_score: float
    context_notes: str
    active_conflicts: list[str] = Field(default_factory=list)
    dependencies: list[str] = Field(default_factory=list)
    dependents_impacted: list[str] = Field(default_factory=list)


class RetrievalResponse(BaseModel):
    """Full response returned by context-aware memory retrieval."""

    query: str
    answer: str = ""
    since_date: Optional[str] = None
    previous_facts: list[dict[str, Any]] = Field(default_factory=list)
    rejected_claims: list[dict[str, Any]] = Field(default_factory=list)
    as_of: datetime
    target_context: dict[str, str]
    results: list[RetrievedMemory]
    unknown_entities: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ConflictResolveRequest(BaseModel):
    """Manual resolution decision for a disputed or pending conflict."""

    resolution: str = "accept_incoming"  # accept_incoming | keep_existing | dismiss
    winner_memory_id: Optional[str] = None
    resolved_by: str = "admin:reviewer"
    note: Optional[str] = None


class UserTrustReport(BaseModel):
    """Per-source/user dynamic trust summary derived from historical ingestion outcomes."""

    source_id: str
    source_type: str
    base_reliability: float
    effective_trust: float
    total_submissions: int
    current_count: int
    rejected_count: int
    disputed_count: int
    future_date_violations: int
    fake_version_violations: int
    flagged: bool = False
    flag_reason: Optional[str] = None


class UserPublic(BaseModel):
    """Public user profile returned to clients (never includes password hash)."""

    id: str
    name: str
    email: str
    created_at: datetime
    last_project_id: Optional[str] = None
    last_tab: Optional[str] = None


class UserStateUpdateRequest(BaseModel):
    """Persist user's last active project and workspace tab for session continuity."""

    last_project_id: Optional[str] = None
    last_tab: Optional[str] = None


class UserRecord(UserPublic):
    """Internal stored user record with bcrypt password hash."""

    password_hash: str


class SignupRequest(BaseModel):
    """Account registration payload."""

    name: str
    email: str
    password: str


class LoginRequest(BaseModel):
    """Email/password authentication payload."""

    email: str
    password: str


class AuthResponse(BaseModel):
    """JWT authentication response."""

    token: str
    user: UserPublic


class ProjectCreateRequest(BaseModel):
    """Create a new isolated MemoryMesh project."""

    name: str
    description: str = ""


class ProjectSummary(BaseModel):
    """Project overview returned in the user dashboard."""

    id: str
    name: str
    description: str = ""
    owner_id: str
    owner_name: str = ""
    role: ProjectRole
    title: str = ""
    memory_count: int = 0
    disputed_count: int = 0
    member_count: int = 1
    created_at: datetime


class InviteMemberRequest(BaseModel):
    """L1 Executive invitation payload adding an existing registered user to a project."""

    email: str
    role: ProjectRole = ProjectRole.L3_EMPLOYEE
    title: Optional[str] = None


class UpdateMemberRoleRequest(BaseModel):
    """Payload to assign a collaborator's organizational hierarchy level and title."""

    role: ProjectRole
    title: Optional[str] = None


class ProjectMemberInfo(BaseModel):
    """Collaborator record with organizational hierarchy role/title and factual track record."""

    user_id: str
    name: str
    email: str
    role: ProjectRole
    tier: str = "L3"
    role_label: str = "Employee"
    title: str = "Software Developer"
    is_creator: bool = False
    base_trust: float
    effective_trust: float
    flagged: bool = False
    flag_reason: Optional[str] = None
    added_at: datetime


class CreateInviteLinkRequest(BaseModel):
    """Payload to generate a shareable project invitation link."""

    email: Optional[str] = None
    role: ProjectRole = ProjectRole.L3_EMPLOYEE
    title: Optional[str] = None
    expires_days: int = Field(default=7, ge=1, le=30)


class ProjectInvitationRecord(BaseModel):
    """Persisted shareable invitation token for joining a project."""

    token: str
    project_id: str
    email: Optional[str] = None
    role: ProjectRole = ProjectRole.L3_EMPLOYEE
    title: str = "Software Developer"
    invited_by: str
    invited_by_name: str
    created_at: datetime = Field(default_factory=utc_now)
    expires_at: datetime
    accepted_at: Optional[datetime] = None
    accepted_by: Optional[str] = None


class InvitationPreviewResponse(BaseModel):
    """Safe public metadata returned when inspecting an invite link before signup/login."""

    token: str
    project_id: str
    project_name: str
    invited_by_name: str
    email: Optional[str] = None
    role: ProjectRole
    title: str = "Software Developer"
    expires_at: datetime
    expired: bool = False
    accepted: bool = False


class SourceRecord(BaseModel):
    """Persisted ingestion source provenance record in the `sources` table."""

    id: str = Field(default_factory=lambda: new_id("src"))
    project_id: str = "default"
    user_id: Optional[str] = None
    role: Optional[str] = None
    trust_score: float
    channel: str = "ingest_form"
    raw_text: str
    client_timestamp: Optional[datetime] = None
    server_timestamp: datetime = Field(default_factory=utc_now)


class AuditLogEntry(BaseModel):
    """Persisted deterministic audit entry in the `audit_log` table."""

    id: str = Field(default_factory=lambda: new_id("aud"))
    project_id: str = "default"
    user_id: Optional[str] = None
    author_name: Optional[str] = None
    memory_id: Optional[str] = None
    input_text: str
    candidates: list[str] = Field(default_factory=list)
    decision: str
    verdict: str
    reason: str
    rule_fired: str
    timestamp: datetime = Field(default_factory=utc_now)


class ChatRequest(BaseModel):
    """Chat assistant message payload (statement -> /ingest, question -> /query)."""

    message: str
    context: dict[str, str] = Field(default_factory=dict)
    source_type: Optional[SourceType] = None
    valid_from: Optional[datetime] = None
    tense: Optional[str] = None
    evidence: Optional[str] = None


class ChatMessageRecord(BaseModel):
    """Persisted project-scoped chat history item."""

    id: str = Field(default_factory=lambda: new_id("chat"))
    project_id: str
    user_id: str
    author_name: str
    author_role: ProjectRole
    sender: str  # "user" | "assistant"
    mode: str = "message"  # "message" | "ingest" | "query"
    message: str
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)
