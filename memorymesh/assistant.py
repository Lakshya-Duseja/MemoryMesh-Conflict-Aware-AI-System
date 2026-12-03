"""Project-aware DevOps assistant helpers for team, contributor, and hierarchy questions."""

from __future__ import annotations

import re
from typing import Any, Optional

from memorymesh.confidence import resolve_source_reliability
from memorymesh.engine import MemoryMesh
from memorymesh.models import (
    AuditLogEntry,
    ChatMessageRecord,
    HIERARCHY_METADATA,
    MemoryNode,
    MemoryStatus,
    ProjectRole,
    SourceType,
    UserRecord,
)
from memorymesh.storage import MemoryStore

_QUESTION_STARTERS = re.compile(
    r"^(what(?:'?s)?|which|who(?:'?s)?|whom|whose|when(?:'?s)?|where(?:'?s)?|why(?:'?s)?|how(?:'?s)?|"
    r"is|are|was|were|do|does|did|can|could|would|should|will|has|have|had|"
    r"show|list|tell|explain|summarize|compare|find|check|describe|give|get|status|history)\b",
    re.IGNORECASE,
)

_EMBEDDED_QUESTION_RE = re.compile(
    r"\b(?:which\s+(?:changes|memories|facts|updates|versions?|users?|members?)|"
    r"proposed\s+which|made\s+which|did\s+what|what(?:'?s)?\s+(?:did|does|do|is|are|was|were|the|changes|updates)|"
    r"who\s+(?:is|are|was|were|joined|added|proposed|submitted|owns|leads)|"
    r"bring\s+to\s+the\s+project)\b",
    re.IGNORECASE,
)

_LATEST_MEMBER_RE = re.compile(
    r"\b(?:latest|newest|last|most\s+recent)\s+(?:addition|member|user|collaborator|person|joiner|signup)\b"
    r"|\bwho\s+(?:joined|signed\s+up|was\s+added)\s+(?:last|latest|most\s+recently)\b"
    r"|\blatest\s+addition\s+to\s+(?:our\s+)?team\b",
    re.IGNORECASE,
)

_LATEST_MEMORY_RE = re.compile(
    r"\b(?:latest|newest|last|most\s+recent|recent)\s+(?:\d+\s+)?"
    r"(?:memories|memory\s+(?:in[gj]est(?:ed)?|added|recorded|stored|entry|claim)|facts?|claims?|entries|in[gj]estions?)\b"
    r"|\b(?:latest|newest|last|most\s+recent)\s+memory\b(?!\s+(?:limit|usage|size|cap|allocation|leak|spike|footprint|pool|gb|mb|kb|ram|is\s+\d))"
    r"|\b(?:memor(?:y|ies)|facts?|claims?)\s+(?:in[gj]est(?:ed)?|added|recorded|stored)\s+(?:last|latest|recently)\b",
    re.IGNORECASE,
)

_TEAM_HIERARCHY_RE = re.compile(
    r"\b(?:team\s+members|project\s+members|members\s+of|who\s+is\s+(?:the\s+)?(?:owner|executive)|who\s+owns|"
    r"who\s+are\s+(?:on|in)\s+(?:the\s+)?(?:team|project)|hierarchy|roles\s+in\s+(?:the\s+)?project|"
    r"who\s+(?:is|are)\s+(?:the\s+)?(?:managers?|leads?|employees?|interns?)|list\s+members)\b",
    re.IGNORECASE,
)

_CONTRIBUTION_CUE_RE = re.compile(
    r"\b(?:propos\w*|changes?|contribut\w*|bring\w*|brought|submit\w*|ingest\w*|add(?:ed)?|updat\w*|activity|impact|said)\b",
    re.IGNORECASE,
)

_PERSON_PRONOUN_RE = re.compile(
    r"\b(?:this\s+guy|that\s+guy|this\s+person|that\s+person|this\s+user|this\s+member|"
    r"he|him|his|she|her|hers|they|them|their|the\s+latest\s+member|the\s+newest\s+member)\b",
    re.IGNORECASE,
)

_PROJECT_OVERVIEW_RE = re.compile(
    r"\b(?:project\s+(?:status|summary|overview)|summarize\s+(?:the\s+)?project|"
    r"recent\s+changes|what\s+changed\s+recently|open\s+disputes?|review\s+queue)\b",
    re.IGNORECASE,
)


def is_chat_question(text: str) -> bool:
    """Classify a chat input as a question (-> /query or assistant answer) vs statement (-> /ingest)."""
    cleaned = text.strip()
    if not cleaned:
        return False
    if cleaned.endswith("?"):
        return True
    if _QUESTION_STARTERS.match(cleaned):
        return True
    if _EMBEDDED_QUESTION_RE.search(cleaned):
        return True
    if (
        _LATEST_MEMORY_RE.search(cleaned)
        or _LATEST_MEMBER_RE.search(cleaned)
        or _TEAM_HIERARCHY_RE.search(cleaned)
        or _PROJECT_OVERVIEW_RE.search(cleaned)
    ):
        return True
    return False


def _role_display(role: ProjectRole, title: str = "") -> str:
    meta = HIERARCHY_METADATA[role]
    base = f"{meta['tier']} {meta['label']}"
    return f"{base} · {title}" if title else base


_SOURCE_LABELS = {
    "user_statement": "a personal update",
    "official_ops_log": "an official deployment log",
    "ci_cd_pipeline": "CI/CD pipeline output",
    "documentation": "official documentation",
    "automated_sensor": "automated monitoring",
    "unverified_chat": "an unverified chat note",
    "admin_override": "an executive override",
}

_STATUS_LABELS = {
    "current": "currently active",
    "historical": "no longer active (replaced earlier)",
    "scheduled": "scheduled for later",
    "disputed": "awaiting team review",
    "pending_verification": "awaiting verification",
    "rejected": "blocked (not saved)",
}


def _friendly_source_label(mem: MemoryNode) -> str:
    if not mem.primary_source:
        return "a team note"
    return _SOURCE_LABELS.get(mem.primary_source.source_type.value, "a team note")


def _friendly_status_label(mem: MemoryNode) -> str:
    return _STATUS_LABELS.get(mem.status.value, mem.status.value)


def _match_member_by_name(
    text: str,
    members: list[tuple[UserRecord, ProjectRole, str, Any]],
) -> Optional[tuple[UserRecord, ProjectRole, str, Any]]:
    low = text.lower()
    for user, role, title, added_at in members:
        if user.email.lower() in low or re.search(rf"\b{re.escape(user.name.lower())}\b", low):
            return user, role, title, added_at
    for user, role, title, added_at in members:
        for part in user.name.lower().split():
            if len(part) >= 3 and re.search(rf"\b{re.escape(part)}\b", low):
                return user, role, title, added_at
    for user, role, title, added_at in members:
        if title and re.search(rf"\b{re.escape(title.lower())}\b", low):
            return user, role, title, added_at
    return None


def _resolve_pronoun_member(
    project_id: str,
    store: MemoryStore,
    members: list[tuple[UserRecord, ProjectRole, str, Any]],
) -> Optional[tuple[UserRecord, ProjectRole, str, Any]]:
    by_id = {u.id: (u, r, t, a) for u, r, t, a in members}
    history: list[ChatMessageRecord] = store.list_chat_messages(project_id)
    for msg in reversed(history):
        ctx_uid = (msg.payload or {}).get("context_user_id")
        if ctx_uid and ctx_uid in by_id:
            return by_id[ctx_uid]
    proj = store.get_project(project_id)
    creator_id = proj["owner_id"] if proj else None
    non_creators = [m for m in members if m[0].id != creator_id]
    pool = non_creators or members
    if not pool:
        return None
    return max(pool, key=lambda item: item[3])


def _effective_trust_for_member(
    mesh: MemoryMesh,
    user: UserRecord,
) -> tuple[float, Optional[str]]:
    """Compute factual track-record score purely from submission history (never from org hierarchy)."""
    base = resolve_source_reliability(SourceType.USER_STATEMENT)
    reports = {r.source_id: r for r in mesh.user_trust_reports()}
    rep = reports.get(user.id)
    if rep is None:
        return base, None
    return rep.effective_trust, rep.flag_reason


def answer_project_meta_question(
    question: str,
    project_id: str,
    project_name: str,
    store: MemoryStore,
    mesh: MemoryMesh,
) -> Optional[dict[str, Any]]:
    """Answer genuine team/contributor/hierarchy/overview questions directly from project state."""
    q = question.strip()
    members = store.list_project_members(project_id)
    if not members:
        return None
    proj = store.get_project(project_id)
    creator_id = proj["owner_id"] if proj else None

    # 1. Latest addition to the team / project
    if _LATEST_MEMBER_RE.search(q):
        non_creators = [m for m in members if m[0].id != creator_id]
        execs = [m for m in members if m[1] == ProjectRole.L1_EXECUTIVE]
        exec_name = execs[0][0].name if execs else "Unknown"

        if non_creators:
            newest_user, newest_role, newest_title, joined_at = max(non_creators, key=lambda item: item[3])
            joined_str = joined_at.strftime("%b %d, %Y")
            trust, flag = _effective_trust_for_member(mesh, newest_user)
            mems_by_user = [
                m
                for m in mesh.list_memories()
                if m.primary_source
                and (m.primary_source.user_id == newest_user.id or m.primary_source.source_id == newest_user.id)
            ]
            role_lbl = _role_display(newest_role, newest_title)
            if mems_by_user:
                activity_line = f"So far, they've shared {len(mems_by_user)} project update{'s' if len(mems_by_user) != 1 else ''}."
            else:
                activity_line = "They haven't shared any project updates yet."
            answer = (
                f"The newest member on {project_name} is {newest_user.name} ({newest_user.email}). "
                f"They joined on {joined_str} as {role_lbl}, working with L1 Executive {exec_name} "
                f"in a team of {len(members)}.\n{activity_line}"
            )

            return {
                "verdict": "TEAM_INFO",
                "answer": answer,
                "context_user_id": newest_user.id,
                "since_date": joined_at.date().isoformat(),
                "previous_facts": [],
                "rejected_claims": [],
                "provenance": [
                    {
                        "memory_id": f"member:{newest_user.id}",
                        "content": f"{newest_user.name} ({newest_user.email}) — {role_lbl}, joined {joined_str}",
                        "status": newest_role.value,
                        "confidence": trust,
                        "author": newest_user.name,
                        "user_id": newest_user.id,
                        "role": role_lbl,
                        "recorded_at": joined_at.isoformat(),
                    }
                ],
                "dependency_warnings": [f"Note on reliability history: {flag}"] if flag else [],
            }

        only_user, only_role, only_title, joined_at = members[0]
        joined_str = joined_at.strftime("%b %d, %Y")
        role_lbl = _role_display(only_role, only_title)
        trust, _ = _effective_trust_for_member(mesh, only_user)
        return {
            "verdict": "TEAM_INFO",
            "answer": (
                f"It's just {only_user.name} ({role_lbl}) in {project_name} right now — "
                f"they created the workspace on {joined_str} and no other teammates have joined yet."
            ),
            "context_user_id": only_user.id,
            "since_date": joined_at.date().isoformat(),
            "previous_facts": [],
            "rejected_claims": [],
            "provenance": [
                {
                    "memory_id": f"member:{only_user.id}",
                    "content": f"{only_user.name} ({only_user.email}) — {role_lbl}",
                    "status": only_role.value,
                    "confidence": trust,
                    "author": only_user.name,
                    "user_id": only_user.id,
                    "role": role_lbl,
                    "recorded_at": joined_at.isoformat(),
                }
            ],
            "dependency_warnings": [],
        }

    # 2. Contributor impact / proposed changes
    named_target = _match_member_by_name(q, members)
    pronoun_used = bool(_PERSON_PRONOUN_RE.search(q))
    has_contrib_cue = bool(_CONTRIBUTION_CUE_RE.search(q))

    if (named_target and has_contrib_cue) or (pronoun_used and has_contrib_cue):
        target = named_target or _resolve_pronoun_member(project_id, store, members)
        if target is not None:
            t_user, t_role, t_title, joined_at = target
            role_lbl = _role_display(t_role, t_title)
            trust, flag = _effective_trust_for_member(mesh, t_user)

            all_mems = mesh.list_memories()
            user_mems: list[MemoryNode] = [
                m
                for m in all_mems
                if m.primary_source
                and (m.primary_source.user_id == t_user.id or m.primary_source.source_id == t_user.id)
            ]
            user_audits: list[AuditLogEntry] = [
                a
                for a in mesh.list_audit_log()
                if a.user_id == t_user.id or (a.author_name and t_user.name.lower() in a.author_name.lower())
            ]
            resolutions = [a for a in user_audits if a.verdict == "RESOLVED"]

            curr = [m for m in user_mems if m.status == MemoryStatus.CURRENT]
            hist = [m for m in user_mems if m.status == MemoryStatus.HISTORICAL]
            sched = [m for m in user_mems if m.status == MemoryStatus.SCHEDULED]
            disp = [m for m in user_mems if m.status in (MemoryStatus.DISPUTED, MemoryStatus.PENDING_VERIFICATION)]
            rej = [m for m in user_mems if m.status == MemoryStatus.REJECTED]

            joined_str = joined_at.strftime("%b %d, %Y")

            if not user_mems and not resolutions:
                answer = (
                    f"{t_user.name} ({role_lbl}, joined {joined_str}) "
                    f"hasn't shared any project updates or resolved any conflicts in {project_name} yet."
                )
            else:
                highlights: list[str] = []
                for m in curr[:4]:
                    highlights.append(f"• Active: \"{m.content}\" (via {_friendly_source_label(m)})")
                for m in sched[:2]:
                    highlights.append(f"• Planned for {m.temporal.valid_from.strftime('%b %d, %Y')}: \"{m.content}\"")
                for m in disp[:2]:
                    highlights.append(f"• Needs review: \"{m.content}\"")
                for m in hist[:2]:
                    highlights.append(f"• Earlier update: \"{m.content}\"")
                for m in rej[:2]:
                    highlights.append(f"• Not saved: \"{m.content}\" ({m.rejected_reason or 'blocked by validation'})")
                if resolutions:
                    highlights.append(f"• Resolved {len(resolutions)} team conflict{'s' if len(resolutions) != 1 else ''}")

                summary_bits: list[str] = []
                if curr:
                    summary_bits.append(f"{len(curr)} active")
                if sched:
                    summary_bits.append(f"{len(sched)} planned")
                if hist:
                    summary_bits.append(f"{len(hist)} earlier")
                if disp:
                    summary_bits.append(f"{len(disp)} awaiting review")
                if rej:
                    summary_bits.append(f"{len(rej)} blocked")
                breakdown = f" ({', '.join(summary_bits)})" if summary_bits else ""

                answer = (
                    f"Here is what {t_user.name} ({role_lbl}, joined {joined_str}) has brought to {project_name} — "
                    f"{len(user_mems)} update{'s' if len(user_mems) != 1 else ''}{breakdown}"
                    + (f", plus {len(resolutions)} conflict resolution{'s' if len(resolutions) != 1 else ''}" if resolutions else "")
                    + ":\n"
                    + "\n".join(highlights)
                )

            dep_warnings: list[str] = []
            for m in user_mems:
                for note in m.impact_notes:
                    if note not in dep_warnings:
                        dep_warnings.append(note)
                for imp_id in mesh.graph.get_impacted_by(m.id):
                    dep_m = mesh.get_memory(imp_id)
                    if dep_m:
                        w = f"Impact from {m.id} -> {dep_m.content} ({dep_m.id} marked NEEDS_REVIEW)"
                        if w not in dep_warnings:
                            dep_warnings.append(w)
            if flag:
                dep_warnings.append(f"Track record flag on {t_user.name}: {flag}")

            prov_list = [
                {
                    "memory_id": m.id,
                    "content": m.content,
                    "status": m.status.value,
                    "confidence": m.confidence,
                    "author": t_user.name,
                    "user_id": t_user.id,
                    "role": role_lbl,
                    "recorded_at": m.recorded_at.isoformat(),
                    "evidence": m.primary_source.evidence if m.primary_source else None,
                }
                for m in sorted(user_mems, key=lambda x: x.created_at, reverse=True)[:6]
            ]
            if not prov_list:
                prov_list = [
                    {
                        "memory_id": f"member:{t_user.id}",
                        "content": f"{t_user.name} ({t_user.email}) — {role_lbl}",
                        "status": t_role.value,
                        "confidence": trust,
                        "author": t_user.name,
                        "user_id": t_user.id,
                        "role": role_lbl,
                        "recorded_at": joined_at.isoformat(),
                    }
                ]

            return {
                "verdict": "CONTRIBUTOR",
                "answer": answer,
                "context_user_id": t_user.id,
                "since_date": joined_at.date().isoformat(),
                "previous_facts": [],
                "rejected_claims": [
                    {
                        "id": m.id,
                        "content": m.content,
                        "reason": m.rejected_reason or "Rejected by gatekeeper.",
                        "valid_from": m.temporal.valid_from.date().isoformat(),
                    }
                    for m in rej
                ],
                "provenance": prov_list,
                "dependency_warnings": dep_warnings,
            }

    # 3. Team members & 4-level hierarchy
    if _TEAM_HIERARCHY_RE.search(q):
        by_role: dict[ProjectRole, list[str]] = {r: [] for r in ProjectRole}
        prov_list = []
        for u, r, t, added_at in members:
            trust, _ = _effective_trust_for_member(mesh, u)
            role_lbl = _role_display(r, t)
            by_role[r].append(f"{u.name} [{t}] ({u.email})")
            prov_list.append(
                {
                    "memory_id": f"member:{u.id}",
                    "content": f"{u.name} ({u.email}) — {role_lbl}",
                    "status": r.value,
                    "confidence": trust,
                    "author": u.name,
                    "user_id": u.id,
                    "role": role_lbl,
                    "recorded_at": added_at.isoformat(),
                }
            )
        parts = []
        for r in (ProjectRole.L1_EXECUTIVE, ProjectRole.L2_MANAGER, ProjectRole.L3_EMPLOYEE, ProjectRole.L4_INTERN):
            meta = HIERARCHY_METADATA[r]
            if by_role[r]:
                parts.append(f"• {meta['tier']} {meta['label']}: {', '.join(by_role[r])}")
        answer = (
            f"Here is the team on {project_name} ({len(members)} member{'s' if len(members) != 1 else ''}):\n"
            + "\n".join(parts)
            + "\n\nRoles determine who manages invites and reviews conflicts, while verified logs, evidence, and timestamps always decide which facts are true."
        )
        return {
            "verdict": "TEAM_INFO",
            "answer": answer,
            "context_user_id": members[-1][0].id,
            "since_date": None,
            "previous_facts": [],
            "rejected_claims": [],
            "provenance": prov_list,
            "dependency_warnings": [],
        }

    # 4. Latest / recent ingested memories
    if _LATEST_MEMORY_RE.search(q):
        recent = sorted(mesh.list_memories(), key=lambda m: (m.created_at, m.recorded_at), reverse=True)
        if not recent:
            return {
                "verdict": "PROJECT_STATUS",
                "answer": f"Nothing has been saved in {project_name} yet — tell me a fact or upload a log to get started.",
                "since_date": None,
                "previous_facts": [],
                "rejected_claims": [],
                "provenance": [],
                "dependency_warnings": [],
            }
        top = recent[0]
        src = top.primary_source
        author = (src.author if src else None) or (src.source_id if src else "someone on the team")
        ts_str = top.created_at.strftime("%b %d, %Y")
        answer = (
            f"The most recent update in {project_name} is: \"{top.content}\"\n"
            f"Shared by {author} on {ts_str} via {_friendly_source_label(top)} ({_friendly_status_label(top)})."
        )
        if len(recent) > 1:
            others = "\n".join(
                f"• \"{m.content}\" — by {(m.primary_source.author if m.primary_source else 'unknown')} ({_friendly_status_label(m)})"
                for m in recent[1:5]
            )
            answer += f"\n\nJust before that:\n{others}"

        prov_list = [
            {
                "memory_id": m.id,
                "content": m.content,
                "status": m.status.value,
                "confidence": m.confidence,
                "author": (m.primary_source.author if m.primary_source else None) or "unknown",
                "user_id": m.primary_source.user_id if m.primary_source else None,
                "role": m.primary_source.role if m.primary_source else None,
                "recorded_at": m.recorded_at.isoformat(),
                "evidence": m.primary_source.evidence if m.primary_source else None,
            }
            for m in recent[:5]
        ]
        return {
            "verdict": "PROJECT_STATUS",
            "answer": answer,
            "context_user_id": src.user_id if src else None,
            "since_date": top.temporal.valid_from.date().isoformat() if top.temporal.valid_from else None,
            "previous_facts": [],
            "rejected_claims": [],
            "provenance": prov_list,
            "dependency_warnings": list(top.impact_notes),
        }

    # 5. Project overview / recent changes
    if _PROJECT_OVERVIEW_RE.search(q):
        summary = mesh.summary()
        by_st = summary["by_status"]
        audits = mesh.list_audit_log()[:4]
        disp_mems = [
            m
            for m in mesh.list_memories()
            if m.needs_review or m.status in (MemoryStatus.DISPUTED, MemoryStatus.PENDING_VERIFICATION)
        ]
        stat_bits: list[str] = []
        if by_st.get("current"):
            stat_bits.append(f"{by_st['current']} active")
        if by_st.get("scheduled"):
            stat_bits.append(f"{by_st['scheduled']} planned")
        if by_st.get("historical"):
            stat_bits.append(f"{by_st['historical']} past")
        if summary["needs_review_count"]:
            stat_bits.append(f"{summary['needs_review_count']} needing review")
        if by_st.get("rejected"):
            stat_bits.append(f"{by_st['rejected']} blocked")
        stat_line = f" ({', '.join(stat_bits)})" if stat_bits else ""
        recent_lines = "\n".join(
            f"• {a.author_name or a.user_id}: \"{a.input_text}\"" for a in audits
        )
        total = summary["total_memories"]
        if total == 0:
            answer = f"{project_name} doesn't have any saved updates yet."
        else:
            answer = f"{project_name} currently tracks {total} update{'s' if total != 1 else ''}{stat_line}."
            if recent_lines:
                answer += f"\n\nRecent activity:\n{recent_lines}"
        return {
            "verdict": "PROJECT_STATUS",
            "answer": answer,
            "since_date": None,
            "previous_facts": [],
            "rejected_claims": [],
            "provenance": [],
            "dependency_warnings": [
                f"Needs review: {m.content}" for m in disp_mems[:5]
            ],
        }

    return None
