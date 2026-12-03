"""FastAPI web server and multi-user, project-scoped REST API for MemoryMesh."""

from __future__ import annotations

from datetime import datetime, timedelta
import os
from pathlib import Path
import re
import secrets
import sys
from typing import Any, Optional

from dateutil import parser as dateutil_parser
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
import jwt

from memorymesh.assistant import answer_project_meta_question, is_chat_question
from memorymesh.auth import (
    create_access_token,
    decode_access_token,
    hash_password,
    resolve_jwt_secret,
    verify_password,
)
from memorymesh.confidence import resolve_source_reliability
from memorymesh.engine import MemoryMesh
from memorymesh.extractor import infer_evidence_source_type
from memorymesh.models import (
    AuthResponse,
    ChatMessageRecord,
    ChatRequest,
    ConflictResolveRequest,
    CreateInviteLinkRequest,
    HIERARCHY_METADATA,
    InvitationPreviewResponse,
    InviteMemberRequest,
    LoginRequest,
    MemoryIngestRequest,
    MemoryStatus,
    ProjectCreateRequest,
    ProjectInvitationRecord,
    ProjectMemberInfo,
    ProjectRole,
    ProjectSummary,
    RetrievalQuery,
    SignupRequest,
    SourceType,
    UpdateMemberRoleRequest,
    UserPublic,
    UserRecord,
    UserStateUpdateRequest,
    default_title_for_role,
    utc_now,
)
from memorymesh.registry import TechRegistry
from memorymesh.storage import MemoryStore

STATIC_DIR = Path(__file__).parent / "static"


def create_app(db_path: Optional[str | Path] = None) -> FastAPI:
    app = FastAPI(
        title="MemoryMesh API",
        description="Conflict-Aware, Multi-User, Project-Isolated Temporal AI Memory",
        version="0.2.0",
    )
    store = MemoryStore(db_path=db_path)
    shared_registry = TechRegistry(store)
    jwt_secret = resolve_jwt_secret(db_path=db_path)
    mesh_cache: dict[str, MemoryMesh] = {}

    app.state.store = store
    app.state.registry = shared_registry

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def get_project_mesh(project_id: str) -> MemoryMesh:
        if project_id not in mesh_cache:
            mesh_cache[project_id] = MemoryMesh(
                store=store,
                project_id=project_id,
                registry=shared_registry,
            )
        return mesh_cache[project_id]

    def get_current_user(authorization: Optional[str] = Header(default=None)) -> UserRecord:
        if not authorization or not authorization.lower().startswith("bearer "):
            raise HTTPException(status_code=401, detail="Authentication required")
        token = authorization.split(" ", 1)[1].strip()
        if not token:
            raise HTTPException(status_code=401, detail="Authentication required")
        try:
            payload = decode_access_token(token, jwt_secret)
        except jwt.InvalidTokenError as exc:
            raise HTTPException(status_code=401, detail="Invalid or expired session token") from exc
        user_id = str(payload.get("sub") or "")
        user = store.get_user_by_id(user_id)
        if not user:
            raise HTTPException(status_code=401, detail="User account no longer exists")
        return user

    def require_project_access(
        project_id: str,
        user: UserRecord,
        allowed_roles: Optional[set[ProjectRole]] = None,
    ) -> tuple[dict[str, Any], ProjectRole]:
        proj = store.get_project(project_id)
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        role = store.get_member_role(project_id, user.id)
        if role is None:
            raise HTTPException(status_code=403, detail="You do not have access to this project")
        if allowed_roles is not None and role not in allowed_roles:
            allowed_str = ", ".join(sorted(r.value for r in allowed_roles))
            raise HTTPException(
                status_code=403,
                detail=f"Action requires project role: {allowed_str} (your role: {role.value})",
            )
        return proj, role

    def _user_public(user: UserRecord) -> UserPublic:
        last_proj = user.last_project_id
        last_tab = user.last_tab
        if last_proj and store.get_member_role(last_proj, user.id) is None:
            last_proj = None
            last_tab = None
        return UserPublic(
            id=user.id,
            name=user.name,
            email=user.email,
            created_at=user.created_at,
            last_project_id=last_proj,
            last_tab=last_tab,
        )

    def _project_summary(project_id: str, role: ProjectRole) -> ProjectSummary:
        for ps in store.list_projects_for_user(
            next(u.id for u, r, _, _ in store.list_project_members(project_id) if r == role)
        ):
            if ps.id == project_id:
                return ps
        proj = store.get_project(project_id)
        assert proj is not None
        owner = store.get_user_by_id(proj["owner_id"])
        return ProjectSummary(
            id=project_id,
            name=proj["name"],
            description=proj["description"],
            owner_id=proj["owner_id"],
            owner_name=owner.name if owner else proj["owner_id"],
            role=role,
            title=default_title_for_role(role),
            created_at=proj["created_at"],
        )

    def _build_member_info(
        project_id: str,
        member_user: UserRecord,
        role: ProjectRole,
        title: str,
        added_at: datetime,
    ) -> ProjectMemberInfo:
        mesh = get_project_mesh(project_id)
        proj = store.get_project(project_id)
        meta = HIERARCHY_METADATA[role]
        # Factual statement baseline is identical (0.72) across all org tiers; track record adjusts it.
        base_trust = resolve_source_reliability(SourceType.USER_STATEMENT)
        reports = {r.source_id: r for r in mesh.user_trust_reports()}
        rep = reports.get(member_user.id)
        eff = rep.effective_trust if rep else base_trust
        return ProjectMemberInfo(
            user_id=member_user.id,
            name=member_user.name,
            email=member_user.email,
            role=role,
            tier=str(meta["tier"]),
            role_label=str(meta["label"]),
            title=title or str(meta["default_title"]),
            is_creator=bool(proj and proj["owner_id"] == member_user.id),
            base_trust=base_trust,
            effective_trust=eff,
            flagged=rep.flagged if rep else False,
            flag_reason=rep.flag_reason if rep else None,
            added_at=added_at,
        )

    def _ingest_for_user(
        project_id: str,
        user: UserRecord,
        role: ProjectRole,
        req: MemoryIngestRequest,
        channel: str = "ingest_form",
    ):
        mesh = get_project_mesh(project_id)
        rec = store.get_member_record(project_id, user.id)
        title = rec[1] if rec else default_title_for_role(role)
        meta = HIERARCHY_METADATA[role]
        role_display = f"{meta['tier']} {meta['label']} · {title}"
        # Evaluate objective evidence & source type, never elevating reliability from org hierarchy rank.
        resolved_source_type, resolved_evidence = infer_evidence_source_type(
            req.content,
            req.source_type,
            req.evidence,
        )
        secured_req = req.model_copy(
            update={
                "source_id": user.id,
                "user_id": user.id,
                "author": user.name,
                "project_role": role_display,
                "channel": channel,
                "source_type": resolved_source_type,
                "evidence": resolved_evidence,
                "reliability": None,
            }
        )
        results = mesh.ingest_compound(secured_req)
        if len(results) == 1:
            return results[0]
        primary = results[-1].model_copy()
        primary.rationale = " | ".join(
            f"[{r.action.value.upper()}] {r.memory.content}: {r.rationale}" for r in results
        )
        return primary

    # ------------------------------------------------------------------
    # Public SPA & Health Clock
    # ------------------------------------------------------------------
    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        if not html_path.exists():
            return HTMLResponse("<h1>MemoryMesh API Running</h1>")
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/health/clock")
    def get_server_clock():
        now = utc_now()
        reg_ts, reg_src = shared_registry.last_synced_info()
        return {
            "server_time": now.isoformat(),
            "server_date": now.date().isoformat(),
            "server_display_date": f"{now.day} {now.strftime('%b %Y')}",
            "registry_last_live_sync": reg_ts,
            "registry_source": reg_src,
        }

    # ------------------------------------------------------------------
    # Authentication (Signup / Login / Me / Logout)
    # ------------------------------------------------------------------
    @app.post("/api/auth/signup", response_model=AuthResponse)
    def signup(req: SignupRequest):
        name = req.name.strip()
        email = req.email.strip().lower()
        if not name:
            raise HTTPException(status_code=400, detail="Name is required")
        if "@" not in email or "." not in email.split("@")[-1]:
            raise HTTPException(status_code=400, detail="Valid email address is required")
        if len(req.password) < 4:
            raise HTTPException(status_code=400, detail="Password must be at least 4 characters")
        if store.get_user_by_email(email):
            raise HTTPException(status_code=409, detail="An account with this email already exists")

        pw_hash = hash_password(req.password)
        user = store.create_user(name=name, email=email, password_hash=pw_hash)
        token = create_access_token(user.id, user.email, user.name, jwt_secret)
        return AuthResponse(token=token, user=_user_public(user))

    @app.post("/api/auth/login", response_model=AuthResponse)
    def login(req: LoginRequest):
        email = req.email.strip().lower()
        user = store.get_user_by_email(email)
        if not user or not verify_password(req.password, user.password_hash):
            raise HTTPException(status_code=401, detail="Invalid email or password")
        token = create_access_token(user.id, user.email, user.name, jwt_secret)
        return AuthResponse(token=token, user=_user_public(user))

    @app.get("/api/auth/me", response_model=UserPublic)
    def auth_me(user: UserRecord = Depends(get_current_user)):
        return _user_public(user)

    @app.patch("/api/auth/state", response_model=UserPublic)
    def update_auth_state(req: UserStateUpdateRequest, user: UserRecord = Depends(get_current_user)):
        proj_id = req.last_project_id
        tab = req.last_tab
        if proj_id and store.get_member_role(proj_id, user.id) is None:
            proj_id = None
            tab = None
        updated = store.update_user_state(user.id, proj_id, tab)
        return _user_public(updated or user)

    @app.post("/api/auth/logout")
    def logout():
        return {"message": "Logged out"}

    # ------------------------------------------------------------------
    # Projects & Collaborators
    # ------------------------------------------------------------------
    @app.get("/api/projects", response_model=list[ProjectSummary])
    def list_projects(user: UserRecord = Depends(get_current_user)):
        return store.list_projects_for_user(user.id)

    @app.post("/api/projects", response_model=ProjectSummary)
    def create_project(req: ProjectCreateRequest, user: UserRecord = Depends(get_current_user)):
        name = req.name.strip()
        if not name:
            raise HTTPException(status_code=400, detail="Project name is required")
        proj = store.create_project(name=name, description=req.description, owner_id=user.id)
        return ProjectSummary(
            id=proj["id"],
            name=proj["name"],
            description=proj["description"],
            owner_id=user.id,
            owner_name=user.name,
            role=ProjectRole.L1_EXECUTIVE,
            title="Founder",
            memory_count=0,
            disputed_count=0,
            member_count=1,
            created_at=proj["created_at"],
        )

    @app.get("/api/projects/{project_id}", response_model=ProjectSummary)
    def get_project(project_id: str, user: UserRecord = Depends(get_current_user)):
        _, role = require_project_access(project_id, user)
        for ps in store.list_projects_for_user(user.id):
            if ps.id == project_id:
                return ps
        return _project_summary(project_id, role)

    @app.get("/api/projects/{project_id}/members", response_model=list[ProjectMemberInfo])
    def list_members(project_id: str, user: UserRecord = Depends(get_current_user)):
        require_project_access(project_id, user)
        return [
            _build_member_info(project_id, mu, mrole, mtitle, added_at)
            for mu, mrole, mtitle, added_at in store.list_project_members(project_id)
        ]

    @app.post("/api/projects/{project_id}/members", response_model=ProjectMemberInfo)
    def invite_member(
        project_id: str,
        req: InviteMemberRequest,
        user: UserRecord = Depends(get_current_user),
    ):
        require_project_access(project_id, user, allowed_roles={ProjectRole.L1_EXECUTIVE})
        target = store.get_user_by_email(req.email)
        if not target:
            raise HTTPException(status_code=404, detail="User must sign up first")
        if store.get_member_role(project_id, target.id) is not None:
            raise HTTPException(status_code=409, detail="User is already a member of this project")
        final_title, added_at = store.upsert_project_member(project_id, target.id, req.role, req.title)
        return _build_member_info(project_id, target, req.role, final_title, added_at)

    @app.patch("/api/projects/{project_id}/members/{member_user_id}", response_model=ProjectMemberInfo)
    def update_member_role(
        project_id: str,
        member_user_id: str,
        req: UpdateMemberRoleRequest,
        user: UserRecord = Depends(get_current_user),
    ):
        proj, _ = require_project_access(project_id, user, allowed_roles={ProjectRole.L1_EXECUTIVE})
        if member_user_id == proj["owner_id"] and req.role != ProjectRole.L1_EXECUTIVE:
            raise HTTPException(status_code=400, detail="Cannot demote the project creator from L1 Executive")
        if store.get_member_role(project_id, member_user_id) is None:
            raise HTTPException(status_code=404, detail="Member not found in project")
        target = store.get_user_by_id(member_user_id)
        if not target:
            raise HTTPException(status_code=404, detail="User not found")
        final_title, added_at = store.upsert_project_member(project_id, member_user_id, req.role, req.title)
        return _build_member_info(project_id, target, req.role, final_title, added_at)

    @app.delete("/api/projects/{project_id}/members/{member_user_id}")
    def remove_member(
        project_id: str,
        member_user_id: str,
        user: UserRecord = Depends(get_current_user),
    ):
        proj, _ = require_project_access(project_id, user, allowed_roles={ProjectRole.L1_EXECUTIVE})
        if member_user_id == proj["owner_id"]:
            raise HTTPException(status_code=400, detail="Cannot remove the project creator")
        if not store.remove_project_member(project_id, member_user_id):
            raise HTTPException(status_code=404, detail="Member not found in project")
        return {"message": "Member removed"}

    # ------------------------------------------------------------------
    # Shareable Invite Links
    # ------------------------------------------------------------------
    @app.get("/api/projects/{project_id}/invitations")
    def list_project_invitations(project_id: str, user: UserRecord = Depends(get_current_user)):
        require_project_access(project_id, user, allowed_roles={ProjectRole.L1_EXECUTIVE})
        return store.list_invitations(project_id)

    @app.post("/api/projects/{project_id}/invitations")
    def create_project_invitation(
        project_id: str,
        req: CreateInviteLinkRequest,
        request: Request,
        user: UserRecord = Depends(get_current_user),
    ):
        require_project_access(project_id, user, allowed_roles={ProjectRole.L1_EXECUTIVE})
        email_norm = req.email.strip().lower() if req.email and req.email.strip() else None
        if email_norm:
            if "@" not in email_norm or "." not in email_norm.split("@")[-1]:
                raise HTTPException(status_code=400, detail="Valid email address is required")
            existing_user = store.get_user_by_email(email_norm)
            if existing_user and store.get_member_role(project_id, existing_user.id) is not None:
                raise HTTPException(status_code=409, detail="User is already a member of this project")

        now = utc_now()
        token = secrets.token_urlsafe(24)
        inv = ProjectInvitationRecord(
            token=token,
            project_id=project_id,
            email=email_norm,
            role=req.role,
            title=default_title_for_role(req.role, req.title),
            invited_by=user.id,
            invited_by_name=user.name,
            created_at=now,
            expires_at=now + timedelta(days=req.expires_days),
        )
        store.create_invitation(inv)
        base_url = str(request.base_url).rstrip("/")
        invite_path = f"/?invite={token}"
        return {
            "invitation": inv,
            "invite_path": invite_path,
            "invite_url": f"{base_url}{invite_path}",
        }

    @app.delete("/api/projects/{project_id}/invitations/{token}")
    def revoke_project_invitation(
        project_id: str,
        token: str,
        user: UserRecord = Depends(get_current_user),
    ):
        require_project_access(project_id, user, allowed_roles={ProjectRole.L1_EXECUTIVE})
        if not store.revoke_invitation(token, project_id):
            raise HTTPException(status_code=404, detail="Invite link not found")
        return {"message": "Invite link revoked"}

    @app.get("/api/invitations/{token}", response_model=InvitationPreviewResponse)
    def preview_invitation(token: str):
        inv = store.get_invitation(token)
        if not inv:
            raise HTTPException(status_code=404, detail="Invite link is invalid or was revoked")
        proj = store.get_project(inv.project_id)
        if not proj:
            raise HTTPException(status_code=404, detail="Project no longer exists")
        now = utc_now()
        return InvitationPreviewResponse(
            token=inv.token,
            project_id=inv.project_id,
            project_name=proj["name"],
            invited_by_name=inv.invited_by_name,
            email=inv.email,
            role=inv.role,
            title=inv.title,
            expires_at=inv.expires_at,
            expired=now > inv.expires_at,
            accepted=inv.accepted_at is not None,
        )

    @app.post("/api/invitations/{token}/accept", response_model=ProjectSummary)
    def accept_invitation(token: str, user: UserRecord = Depends(get_current_user)):
        inv = store.get_invitation(token)
        if not inv:
            raise HTTPException(status_code=404, detail="Invite link is invalid or was revoked")
        proj = store.get_project(inv.project_id)
        if not proj:
            raise HTTPException(status_code=404, detail="Project no longer exists")
        now = utc_now()
        if inv.accepted_at is not None:
            raise HTTPException(status_code=410, detail="This invite link has already been used")
        if now > inv.expires_at:
            raise HTTPException(status_code=410, detail="This invite link has expired")
        if inv.email and user.email.lower() != inv.email.lower():
            raise HTTPException(
                status_code=403,
                detail=f"This invite link was issued for {inv.email}; you are logged in as {user.email}.",
            )

        existing_role = store.get_member_role(inv.project_id, user.id)
        final_role = existing_role or inv.role
        if existing_role is None:
            store.upsert_project_member(inv.project_id, user.id, inv.role, inv.title)
        store.mark_invitation_accepted(token, user.id, now)

        for ps in store.list_projects_for_user(user.id):
            if ps.id == inv.project_id:
                return ps
        return _project_summary(inv.project_id, final_role)

    # ------------------------------------------------------------------
    # Project-Scoped MemoryMesh Endpoints
    # ------------------------------------------------------------------
    @app.get("/api/projects/{project_id}/summary")
    def get_project_summary(project_id: str, user: UserRecord = Depends(get_current_user)):
        require_project_access(project_id, user)
        return get_project_mesh(project_id).summary()

    @app.get("/api/projects/{project_id}/graph")
    def get_project_graph(
        project_id: str,
        include_entities: bool = True,
        user: UserRecord = Depends(get_current_user),
    ):
        require_project_access(project_id, user)
        return get_project_mesh(project_id).export_graph(include_entities=include_entities)

    @app.get("/api/projects/{project_id}/memories")
    def list_project_memories(
        project_id: str,
        status: Optional[MemoryStatus] = None,
        subject: Optional[str] = None,
        user: UserRecord = Depends(get_current_user),
    ):
        require_project_access(project_id, user)
        return get_project_mesh(project_id).list_memories(status=status, subject=subject)

    @app.get("/api/projects/{project_id}/memories/{memory_id}")
    def get_project_memory_audit(
        project_id: str,
        memory_id: str,
        user: UserRecord = Depends(get_current_user),
    ):
        require_project_access(project_id, user)
        audit = get_project_mesh(project_id).get_provenance_audit(memory_id)
        if not audit:
            raise HTTPException(status_code=404, detail="Memory not found")
        return audit

    @app.delete("/api/projects/{project_id}/memories/{memory_id}")
    def delete_project_memory(
        project_id: str,
        memory_id: str,
        user: UserRecord = Depends(get_current_user),
    ):
        _, role = require_project_access(project_id, user)
        mesh = get_project_mesh(project_id)
        mem = mesh.get_memory(memory_id)
        if not mem:
            raise HTTPException(status_code=404, detail="Memory not found")
        is_author = bool(mem.primary_source and mem.primary_source.user_id == user.id)
        if role not in (ProjectRole.L1_EXECUTIVE, ProjectRole.L2_MANAGER) and not is_author:
            raise HTTPException(
                status_code=403,
                detail="Only L1 Executive, L2 Manager, or the original author can remove this memory.",
            )
        restored = mesh.delete_memory(memory_id, deleted_by=user.name, user_id=user.id)
        return {"deleted": memory_id, "restored_memory_ids": restored}

    @app.get("/api/projects/{project_id}/timeline")
    def get_project_timeline(
        project_id: str,
        subject: Optional[str] = None,
        attribute: Optional[str] = None,
        as_of: Optional[str] = None,
        user: UserRecord = Depends(get_current_user),
    ):
        require_project_access(project_id, user)
        as_of_dt: Optional[datetime] = None
        if as_of:
            try:
                as_of_dt = dateutil_parser.parse(as_of)
            except (ValueError, TypeError) as exc:
                raise HTTPException(status_code=400, detail=f"Invalid as_of timestamp: {exc}") from exc
        return get_project_mesh(project_id).timeline(subject=subject, attribute=attribute, as_of=as_of_dt)

    @app.post("/api/projects/{project_id}/memories/ingest")
    def ingest_project_memory(
        project_id: str,
        req: MemoryIngestRequest,
        user: UserRecord = Depends(get_current_user),
    ):
        _, role = require_project_access(project_id, user)
        return _ingest_for_user(project_id, user, role, req, channel="ingest_form")

    @app.post("/api/projects/{project_id}/query")
    def query_project_memories(
        project_id: str,
        query: RetrievalQuery,
        user: UserRecord = Depends(get_current_user),
    ):
        require_project_access(project_id, user)
        return get_project_mesh(project_id).query(
            query.query,
            context=query.context,
            as_of=query.as_of,
            include_historical=query.include_historical,
            include_scheduled=query.include_scheduled,
            include_disputed=query.include_disputed,
            include_rejected=query.include_rejected,
            min_confidence=query.min_confidence,
            top_k=query.top_k,
            subject_filter=query.subject_filter,
        )

    @app.get("/api/projects/{project_id}/conflicts")
    def list_project_conflicts(project_id: str, user: UserRecord = Depends(get_current_user)):
        require_project_access(project_id, user)
        return get_project_mesh(project_id).list_conflicts()

    @app.post("/api/projects/{project_id}/conflicts/{conflict_id}/resolve")
    def resolve_project_conflict(
        project_id: str,
        conflict_id: str,
        req: ConflictResolveRequest,
        user: UserRecord = Depends(get_current_user),
    ):
        _, role = require_project_access(
            project_id,
            user,
            allowed_roles={ProjectRole.L1_EXECUTIVE, ProjectRole.L2_MANAGER},
        )
        meta = HIERARCHY_METADATA[role]
        secured = req.model_copy(update={"resolved_by": f"{user.name} ({meta['tier']} {meta['label']})"})
        try:
            return get_project_mesh(project_id).resolve_conflict(conflict_id, secured)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/projects/{project_id}/audit-log")
    def list_project_audit_log(project_id: str, user: UserRecord = Depends(get_current_user)):
        require_project_access(project_id, user)
        return get_project_mesh(project_id).list_audit_log()

    @app.get("/api/projects/{project_id}/users/trust")
    def get_project_user_trust(project_id: str, user: UserRecord = Depends(get_current_user)):
        require_project_access(project_id, user)
        return get_project_mesh(project_id).user_trust_reports()

    @app.get("/api/projects/{project_id}/registry/check")
    def check_project_registry(
        project_id: str,
        product: str,
        version: str,
        as_of: Optional[str] = None,
        user: UserRecord = Depends(get_current_user),
    ):
        require_project_access(project_id, user)
        as_of_dt: Optional[datetime] = None
        if as_of:
            try:
                as_of_dt = dateutil_parser.parse(as_of)
            except (ValueError, TypeError) as exc:
                raise HTTPException(status_code=400, detail=f"Invalid as_of timestamp: {exc}") from exc
        return shared_registry.check_version(product, version, event_time=as_of_dt)

    # ------------------------------------------------------------------
    # Project-Scoped DevOps Assistant Chat
    # ------------------------------------------------------------------
    @app.get("/api/projects/{project_id}/chat", response_model=list[ChatMessageRecord])
    def get_project_chat_history(project_id: str, user: UserRecord = Depends(get_current_user)):
        require_project_access(project_id, user)
        return store.list_chat_messages(project_id)

    @app.post("/api/projects/{project_id}/chat")
    def post_project_chat_message(
        project_id: str,
        req: ChatRequest,
        user: UserRecord = Depends(get_current_user),
    ):
        proj, role = require_project_access(project_id, user)
        text = req.message.strip()
        if not text:
            raise HTTPException(status_code=400, detail="Message must not be empty")

        mesh = get_project_mesh(project_id)
        is_q = is_chat_question(text)

        user_msg = ChatMessageRecord(
            project_id=project_id,
            user_id=user.id,
            author_name=user.name,
            author_role=role,
            sender="user",
            mode="query" if is_q else "ingest",
            message=text,
            payload={},
        )
        store.save_chat_message(user_msg)

        if is_q:
            meta = answer_project_meta_question(text, project_id, proj["name"], store, mesh)
            if meta is not None:
                assistant_payload = {"mode": "query", **meta}
                assistant_msg = ChatMessageRecord(
                    project_id=project_id,
                    user_id=user.id,
                    author_name="MemoryMesh Assistant",
                    author_role=role,
                    sender="assistant",
                    mode="query",
                    message=meta["answer"],
                    payload=assistant_payload,
                )
                store.save_chat_message(assistant_msg)
                return {
                    "mode": "query",
                    "user_message": user_msg,
                    "assistant_message": assistant_msg,
                }

            q_resp = mesh.query(text, context=req.context)
            prov_items: list[dict[str, Any]] = []
            dep_warnings: list[str] = list(q_resp.warnings)
            for item in q_resp.results:
                mem = item.memory
                p = mem.primary_source
                prov_items.append(
                    {
                        "memory_id": mem.id,
                        "content": mem.content,
                        "status": mem.status.value,
                        "confidence": mem.confidence,
                        "author": (p.author if p else None) or (p.source_id if p else "unknown"),
                        "user_id": p.user_id if p else None,
                        "role": p.role if p else None,
                        "recorded_at": mem.recorded_at.isoformat(),
                        "evidence": p.evidence if p else None,
                    }
                )
                for dep_id in item.dependents_impacted:
                    dep_mem = mesh.get_memory(dep_id)
                    if dep_mem:
                        dep_warnings.append(
                            f"Heads up — \"{dep_mem.content}\" may be affected and should be double-checked."
                        )
                if mem.needs_review:
                    dep_warnings.append(
                        "Needs a quick review: "
                        + (mem.impact_notes[0] if mem.impact_notes else mem.status_reason or mem.content)
                    )
                for note in mem.impact_notes:
                    if note not in dep_warnings:
                        dep_warnings.append(note)

            dep_warnings = list(dict.fromkeys(dep_warnings))
            top_status = (
                q_resp.results[0].memory.status.value.upper() if q_resp.results else "NO_MATCH"
            )
            ctx_uid = next((p["user_id"] for p in prov_items if p.get("user_id")), None)
            assistant_payload = {
                "mode": "query",
                "verdict": top_status,
                "answer": q_resp.answer,
                "context_user_id": ctx_uid,
                "since_date": q_resp.since_date,
                "previous_facts": q_resp.previous_facts,
                "rejected_claims": q_resp.rejected_claims,
                "provenance": prov_items,
                "dependency_warnings": dep_warnings,
            }
            assistant_msg = ChatMessageRecord(
                project_id=project_id,
                user_id=user.id,
                author_name="MemoryMesh Assistant",
                author_role=role,
                sender="assistant",
                mode="query",
                message=q_resp.answer or "No matching memory found.",
                payload=assistant_payload,
            )
            store.save_chat_message(assistant_msg)
            return {
                "mode": "query",
                "user_message": user_msg,
                "assistant_message": assistant_msg,
                "query_response": q_resp,
            }

        # Statement -> /ingest
        ing_req = MemoryIngestRequest(
            content=text,
            source_type=req.source_type or SourceType.USER_STATEMENT,
            valid_from=req.valid_from,
            tense=req.tense,
            is_planned=(req.tense == "planned"),
            context=req.context,
            evidence=req.evidence,
        )
        ing_res = _ingest_for_user(project_id, user, role, ing_req, channel="chat")
        mem = ing_res.memory
        p = mem.primary_source
        meta = HIERARCHY_METADATA[role]
        rec = store.get_member_record(project_id, user.id)
        role_display = f"{meta['tier']} {meta['label']} · {rec[1]}" if rec else f"{meta['tier']} {meta['label']}"

        dep_warnings: list[str] = []
        for dep_id in ing_res.impacted_dependents:
            dep_mem = mesh.get_memory(dep_id)
            desc = dep_mem.content if dep_mem else dep_id
            dep_warnings.append(f"\"{desc}\" depends on this and may need a quick check.")
        for note in mem.impact_notes:
            if note not in dep_warnings:
                dep_warnings.append(note)

        src_key = p.source_type.value if p else "user_statement"
        src_friendly = {
            "official_ops_log": "from an official deployment log",
            "ci_cd_pipeline": "from CI/CD pipeline output",
            "documentation": "from official docs",
            "automated_sensor": "from monitoring",
            "unverified_chat": "as an unverified note",
            "user_statement": "",
        }.get(src_key, "")
        src_suffix = f" ({src_friendly})" if src_friendly else ""

        v_upper = (ing_res.verdict or "").upper()
        if v_upper == "ACCEPTED":
            chat_answer = f"Got it — I've saved \"{mem.content}\"{src_suffix}."
        elif v_upper == "REPLACED":
            chat_answer = f"Updated! \"{mem.content}\" is now the active truth{src_suffix}, replacing the earlier version."
            if dep_warnings:
                chat_answer += " Heads up — a related service below may need a quick look."
        elif v_upper == "COEXISTS":
            ctx_txt = ", ".join(f"{k}: {v}" for k, v in (mem.context or {}).items())
            chat_answer = f"Saved \"{mem.content}\"{src_suffix}" + (f" for {ctx_txt}." if ctx_txt else " alongside existing facts.")
        elif v_upper == "DISPUTED":
            chat_answer = (
                f"I noticed \"{mem.content}\" conflicts with something already active, "
                "so I've flagged both for a Manager or Executive to review rather than guessing."
            )
        elif v_upper == "REJECTED":
            reason = mem.rejected_reason or ing_res.rationale
            chat_answer = f"I couldn't save \"{mem.content}\" — {reason}"
        else:
            chat_answer = ing_res.rationale

        assistant_payload = {
            "mode": "ingest",
            "verdict": ing_res.verdict,
            "answer": chat_answer,
            "rationale": ing_res.rationale,
            "gatekeeper_checks": [c.model_dump() for c in ing_res.gatekeeper_checks],
            "provenance": [
                {
                    "memory_id": mem.id,
                    "content": mem.content,
                    "status": mem.status.value,
                    "confidence": mem.confidence,
                    "author": user.name,
                    "user_id": user.id,
                    "role": role_display,
                    "recorded_at": mem.recorded_at.isoformat(),
                    "evidence": p.evidence if p else None,
                    "source_type": src_key,
                }
            ],
            "dependency_warnings": dep_warnings,
        }
        assistant_msg = ChatMessageRecord(
            project_id=project_id,
            user_id=user.id,
            author_name="MemoryMesh Assistant",
            author_role=role,
            sender="assistant",
            mode="ingest",
            message=chat_answer,
            payload=assistant_payload,
        )
        store.save_chat_message(assistant_msg)
        return {
            "mode": "ingest",
            "user_message": user_msg,
            "assistant_message": assistant_msg,
            "ingest_result": ing_res,
        }

    return app


_default_db = os.environ.get("MEMORYMESH_DB_PATH") or (None if "pytest" in sys.modules else "memorymesh.db")
app = create_app(db_path=_default_db)
