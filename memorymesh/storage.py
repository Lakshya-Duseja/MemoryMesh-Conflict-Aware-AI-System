"""Persistence layer for MemoryMesh supporting in-memory, SQLite, and project-scoped storage."""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional

from memorymesh.models import (
    AuditLogEntry,
    ChatMessageRecord,
    ConflictRecord,
    GraphEdge,
    MemoryNode,
    MemoryStatus,
    ProjectInvitationRecord,
    ProjectRole,
    ProjectSummary,
    SourceRecord,
    UserRecord,
    default_title_for_role,
    new_id,
    normalize_project_role,
    utc_now,
)

logger = logging.getLogger("memorymesh.storage")


class MemoryStore:
    """Stores users, projects, project_members, memories, sources, edges, audit_log, and chat."""

    def __init__(self, db_path: Optional[str | Path] = None) -> None:
        self._db_path = str(db_path) if db_path else None
        self._users: dict[str, UserRecord] = {}
        self._projects: dict[str, dict] = {}
        self._project_members: dict[str, dict[str, tuple[ProjectRole, str, datetime]]] = {}
        self._memories: dict[str, MemoryNode] = {}
        self._sources: dict[str, SourceRecord] = {}
        self._edges: dict[str, GraphEdge] = {}
        self._conflicts: dict[str, ConflictRecord] = {}
        self._audit_logs: dict[str, AuditLogEntry] = {}
        self._chat_messages: dict[str, ChatMessageRecord] = {}
        self._invitations: dict[str, ProjectInvitationRecord] = {}
        self._conn: Optional[sqlite3.Connection] = None

        if self._db_path:
            if self._db_path != ":memory:":
                Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
            self._init_schema()
            self._load_all()

    def _ensure_column(self, table: str, column: str, definition: str) -> None:
        assert self._conn is not None
        cols = {row[1] for row in self._conn.execute(f"PRAGMA table_info({table})").fetchall()}
        if column not in cols:
            self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    def _init_schema(self) -> None:
        assert self._conn is not None
        cur = self._conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL,
                last_project_id TEXT,
                last_tab TEXT
            )
            """
        )
        self._ensure_column("users", "last_project_id", "TEXT")
        self._ensure_column("users", "last_tab", "TEXT")
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS projects (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                owner_id TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS project_members (
                project_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                role TEXT NOT NULL,
                title TEXT NOT NULL DEFAULT '',
                added_at TEXT NOT NULL,
                PRIMARY KEY (project_id, user_id)
            )
            """
        )
        self._ensure_column("project_members", "title", "TEXT NOT NULL DEFAULT ''")
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL DEFAULT 'default',
                subject TEXT NOT NULL,
                attribute TEXT NOT NULL,
                status TEXT NOT NULL,
                payload TEXT NOT NULL
            )
            """
        )
        self._ensure_column("memories", "project_id", "TEXT NOT NULL DEFAULT 'default'")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_memories_project ON memories (project_id)")

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS sources (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL DEFAULT 'default',
                user_id TEXT,
                role TEXT,
                trust_score REAL NOT NULL,
                channel TEXT NOT NULL,
                raw_text TEXT NOT NULL,
                client_timestamp TEXT,
                server_timestamp TEXT NOT NULL,
                payload TEXT NOT NULL
            )
            """
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_sources_project ON sources (project_id)")

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS edges (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL DEFAULT 'default',
                source TEXT NOT NULL,
                target TEXT NOT NULL,
                relation TEXT NOT NULL,
                payload TEXT NOT NULL
            )
            """
        )
        self._ensure_column("edges", "project_id", "TEXT NOT NULL DEFAULT 'default'")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_edges_project ON edges (project_id)")

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS conflicts (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL DEFAULT 'default',
                incoming_memory_id TEXT NOT NULL,
                existing_memory_id TEXT NOT NULL,
                action TEXT NOT NULL,
                payload TEXT NOT NULL
            )
            """
        )
        self._ensure_column("conflicts", "project_id", "TEXT NOT NULL DEFAULT 'default'")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_conflicts_project ON conflicts (project_id)")

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_log (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL DEFAULT 'default',
                user_id TEXT,
                memory_id TEXT,
                decision TEXT NOT NULL,
                verdict TEXT NOT NULL,
                rule_fired TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                payload TEXT NOT NULL
            )
            """
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_audit_project ON audit_log (project_id)")

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_messages (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                sender TEXT NOT NULL,
                created_at TEXT NOT NULL,
                payload TEXT NOT NULL
            )
            """
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_chat_project ON chat_messages (project_id)")

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS project_invitations (
                token TEXT PRIMARY KEY,
                project_id TEXT NOT NULL,
                email TEXT,
                role TEXT NOT NULL,
                invited_by TEXT NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                accepted_at TEXT,
                accepted_by TEXT,
                payload TEXT NOT NULL
            )
            """
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_invitations_project ON project_invitations (project_id)")

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS tech_registry (
                product TEXT PRIMARY KEY,
                synced_at TEXT NOT NULL,
                payload TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def _load_all(self) -> None:
        assert self._conn is not None
        cur = self._conn.cursor()

        for uid, name, email, pw_hash, created_at, last_proj, last_tab in cur.execute(
            "SELECT id, name, email, password_hash, created_at, last_project_id, last_tab FROM users"
        ):
            self._users[uid] = UserRecord(
                id=uid,
                name=name,
                email=email,
                password_hash=pw_hash,
                created_at=datetime.fromisoformat(created_at),
                last_project_id=last_proj,
                last_tab=last_tab,
            )

        for pid, name, desc, owner_id, created_at in cur.execute(
            "SELECT id, name, description, owner_id, created_at FROM projects"
        ):
            self._projects[pid] = {
                "id": pid,
                "name": name,
                "description": desc,
                "owner_id": owner_id,
                "created_at": datetime.fromisoformat(created_at),
            }
            self._project_members.setdefault(pid, {})

        for pid, uid, role_str, title_str, added_at in cur.execute(
            "SELECT project_id, user_id, role, title, added_at FROM project_members"
        ):
            norm_role = normalize_project_role(role_str)
            self._project_members.setdefault(pid, {})[uid] = (
                norm_role,
                default_title_for_role(norm_role, title_str),
                datetime.fromisoformat(added_at),
            )

        for (project_id, payload) in cur.execute("SELECT project_id, payload FROM memories"):
            raw = json.loads(payload)
            raw.setdefault("project_id", project_id or "default")
            if "recorded_at" not in raw:
                prov = raw.get("provenance") or []
                raw["recorded_at"] = prov[0].get("recorded_at") if prov else raw.get("created_at")
            node = MemoryNode.model_validate(raw)
            self._memories[node.id] = node

        for (project_id, payload) in cur.execute("SELECT project_id, payload FROM sources"):
            raw = json.loads(payload)
            raw.setdefault("project_id", project_id or "default")
            src = SourceRecord.model_validate(raw)
            self._sources[src.id] = src

        for (project_id, payload) in cur.execute("SELECT project_id, payload FROM edges"):
            raw = json.loads(payload)
            raw.setdefault("project_id", project_id or "default")
            edge = GraphEdge.model_validate(raw)
            self._edges[edge.id] = edge

        for (project_id, payload) in cur.execute("SELECT project_id, payload FROM conflicts"):
            raw = json.loads(payload)
            raw.setdefault("project_id", project_id or "default")
            conf = ConflictRecord.model_validate(raw)
            self._conflicts[conf.id] = conf

        for (project_id, payload) in cur.execute("SELECT project_id, payload FROM audit_log"):
            raw = json.loads(payload)
            raw.setdefault("project_id", project_id or "default")
            entry = AuditLogEntry.model_validate(raw)
            self._audit_logs[entry.id] = entry

        for (payload,) in cur.execute("SELECT payload FROM chat_messages"):
            msg = ChatMessageRecord.model_validate_json(payload)
            self._chat_messages[msg.id] = msg

        for (payload,) in cur.execute("SELECT payload FROM project_invitations"):
            inv = ProjectInvitationRecord.model_validate_json(payload)
            self._invitations[inv.token] = inv

        logger.debug(
            "Loaded %d users, %d projects, %d memories from store",
            len(self._users),
            len(self._projects),
            len(self._memories),
        )

    # ------------------------------------------------------------------
    # Users
    # ------------------------------------------------------------------
    def create_user(self, name: str, email: str, password_hash: str) -> UserRecord:
        email_norm = email.strip().lower()
        now = utc_now()
        user = UserRecord(
            id=new_id("usr"),
            name=name.strip(),
            email=email_norm,
            password_hash=password_hash,
            created_at=now,
        )
        self._users[user.id] = user
        if self._conn is not None:
            self._conn.execute(
                "INSERT INTO users (id, name, email, password_hash, created_at) VALUES (?, ?, ?, ?, ?)",
                (user.id, user.name, user.email, user.password_hash, user.created_at.isoformat()),
            )
            self._conn.commit()
        return user

    def get_user_by_email(self, email: str) -> Optional[UserRecord]:
        email_norm = email.strip().lower()
        for u in self._users.values():
            if u.email == email_norm:
                return u
        return None

    def get_user_by_id(self, user_id: str) -> Optional[UserRecord]:
        return self._users.get(user_id)

    def update_user_state(
        self,
        user_id: str,
        last_project_id: Optional[str],
        last_tab: Optional[str],
    ) -> Optional[UserRecord]:
        user = self._users.get(user_id)
        if not user:
            return None
        user.last_project_id = last_project_id
        user.last_tab = last_tab
        if self._conn is not None:
            self._conn.execute(
                "UPDATE users SET last_project_id = ?, last_tab = ? WHERE id = ?",
                (last_project_id, last_tab, user_id),
            )
            self._conn.commit()
        return user

    # ------------------------------------------------------------------
    # Projects & Project Members
    # ------------------------------------------------------------------
    def create_project(self, name: str, description: str, owner_id: str, owner_title: Optional[str] = None) -> dict:
        now = utc_now()
        pid = new_id("proj")
        proj = {
            "id": pid,
            "name": name.strip(),
            "description": description.strip(),
            "owner_id": owner_id,
            "created_at": now,
        }
        creator_title = default_title_for_role(ProjectRole.L1_EXECUTIVE, owner_title or "Founder")
        self._projects[pid] = proj
        self._project_members.setdefault(pid, {})[owner_id] = (ProjectRole.L1_EXECUTIVE, creator_title, now)
        if self._conn is not None:
            self._conn.execute(
                "INSERT INTO projects (id, name, description, owner_id, created_at) VALUES (?, ?, ?, ?, ?)",
                (pid, proj["name"], proj["description"], owner_id, now.isoformat()),
            )
            self._conn.execute(
                "INSERT INTO project_members (project_id, user_id, role, title, added_at) VALUES (?, ?, ?, ?, ?)",
                (pid, owner_id, ProjectRole.L1_EXECUTIVE.value, creator_title, now.isoformat()),
            )
            self._conn.commit()
        return proj

    def get_project(self, project_id: str) -> Optional[dict]:
        return self._projects.get(project_id)

    def get_member_record(self, project_id: str, user_id: str) -> Optional[tuple[ProjectRole, str, datetime]]:
        return self._project_members.get(project_id, {}).get(user_id)

    def get_member_role(self, project_id: str, user_id: str) -> Optional[ProjectRole]:
        rec = self._project_members.get(project_id, {}).get(user_id)
        return rec[0] if rec else None

    def list_projects_for_user(self, user_id: str) -> list[ProjectSummary]:
        out: list[ProjectSummary] = []
        for pid, proj in self._projects.items():
            members = self._project_members.get(pid, {})
            if user_id not in members:
                continue
            role, title, _ = members[user_id]
            mems = self.list_memories(project_id=pid)
            disp_cnt = sum(
                1
                for m in mems
                if m.status in (MemoryStatus.DISPUTED, MemoryStatus.PENDING_VERIFICATION) or m.needs_review
            )
            owner = self._users.get(proj["owner_id"])
            out.append(
                ProjectSummary(
                    id=pid,
                    name=proj["name"],
                    description=proj["description"],
                    owner_id=proj["owner_id"],
                    owner_name=owner.name if owner else proj["owner_id"],
                    role=role,
                    title=title,
                    memory_count=len(mems),
                    disputed_count=disp_cnt,
                    member_count=len(members),
                    created_at=proj["created_at"],
                )
            )
        out.sort(key=lambda p: p.created_at, reverse=True)
        return out

    def list_project_members(self, project_id: str) -> list[tuple[UserRecord, ProjectRole, str, datetime]]:
        members = self._project_members.get(project_id, {})
        out: list[tuple[UserRecord, ProjectRole, str, datetime]] = []
        for uid, (role, title, added_at) in members.items():
            user = self._users.get(uid)
            if user:
                out.append((user, role, title, added_at))
        rank = {
            ProjectRole.L1_EXECUTIVE: 0,
            ProjectRole.L2_MANAGER: 1,
            ProjectRole.L3_EMPLOYEE: 2,
            ProjectRole.L4_INTERN: 3,
        }
        out.sort(key=lambda item: (rank.get(item[1], 9), item[3]))
        return out

    def upsert_project_member(
        self,
        project_id: str,
        user_id: str,
        role: ProjectRole,
        title: Optional[str] = None,
    ) -> tuple[str, datetime]:
        existing = self._project_members.get(project_id, {}).get(user_id)
        added_at = existing[2] if existing else utc_now()
        final_title = default_title_for_role(role, title)
        self._project_members.setdefault(project_id, {})[user_id] = (role, final_title, added_at)
        if self._conn is not None:
            self._conn.execute(
                "INSERT OR REPLACE INTO project_members (project_id, user_id, role, title, added_at) VALUES (?, ?, ?, ?, ?)",
                (project_id, user_id, role.value, final_title, added_at.isoformat()),
            )
            self._conn.commit()
        return final_title, added_at

    def remove_project_member(self, project_id: str, user_id: str) -> bool:
        members = self._project_members.get(project_id, {})
        if user_id not in members:
            return False
        del members[user_id]
        if self._conn is not None:
            self._conn.execute(
                "DELETE FROM project_members WHERE project_id = ? AND user_id = ?",
                (project_id, user_id),
            )
            self._conn.commit()
        return True

    # ------------------------------------------------------------------
    # Shareable Project Invitations
    # ------------------------------------------------------------------
    def create_invitation(self, inv: ProjectInvitationRecord) -> ProjectInvitationRecord:
        self._invitations[inv.token] = inv
        if self._conn is not None:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO project_invitations
                (token, project_id, email, role, invited_by, created_at, expires_at, accepted_at, accepted_by, payload)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    inv.token,
                    inv.project_id,
                    inv.email,
                    inv.role.value,
                    inv.invited_by,
                    inv.created_at.isoformat(),
                    inv.expires_at.isoformat(),
                    inv.accepted_at.isoformat() if inv.accepted_at else None,
                    inv.accepted_by,
                    inv.model_dump_json(),
                ),
            )
            self._conn.commit()
        return inv

    def get_invitation(self, token: str) -> Optional[ProjectInvitationRecord]:
        return self._invitations.get(token)

    def list_invitations(self, project_id: str) -> list[ProjectInvitationRecord]:
        items = [i for i in self._invitations.values() if i.project_id == project_id]
        return sorted(items, key=lambda i: i.created_at, reverse=True)

    def mark_invitation_accepted(
        self,
        token: str,
        user_id: str,
        accepted_at: datetime,
    ) -> Optional[ProjectInvitationRecord]:
        inv = self._invitations.get(token)
        if not inv:
            return None
        inv.accepted_at = accepted_at
        inv.accepted_by = user_id
        self.create_invitation(inv)
        return inv

    def revoke_invitation(self, token: str, project_id: str) -> bool:
        inv = self._invitations.get(token)
        if not inv or inv.project_id != project_id:
            return False
        del self._invitations[token]
        if self._conn is not None:
            self._conn.execute(
                "DELETE FROM project_invitations WHERE token = ? AND project_id = ?",
                (token, project_id),
            )
            self._conn.commit()
        return True

    # ------------------------------------------------------------------
    # Memories, Sources, Edges, Conflicts, Audit Log, Chat
    # ------------------------------------------------------------------
    def save_memory(self, memory: MemoryNode) -> None:
        """Insert or update a MemoryNode."""
        self._memories[memory.id] = memory
        if self._conn is not None:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO memories (id, project_id, subject, attribute, status, payload)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    memory.id,
                    memory.project_id,
                    memory.claim.subject,
                    memory.claim.attribute,
                    memory.status.value,
                    memory.model_dump_json(),
                ),
            )
            self._conn.commit()

    def get_memory(self, memory_id: str, project_id: Optional[str] = None) -> Optional[MemoryNode]:
        mem = self._memories.get(memory_id)
        if mem and project_id is not None and mem.project_id != project_id:
            return None
        return mem

    def delete_memory(self, memory_id: str, project_id: Optional[str] = None) -> Optional[MemoryNode]:
        """Remove a memory plus its connected edges and conflicts from in-memory and SQLite storage."""
        mem = self.get_memory(memory_id, project_id=project_id)
        if not mem:
            return None
        target_pid = mem.project_id
        self._memories.pop(memory_id, None)

        edge_ids = [
            eid
            for eid, e in self._edges.items()
            if e.project_id == target_pid and (e.source == memory_id or e.target == memory_id)
        ]
        for eid in edge_ids:
            self._edges.pop(eid, None)

        conf_ids = [
            cid
            for cid, c in self._conflicts.items()
            if c.project_id == target_pid and (c.incoming_memory_id == memory_id or c.existing_memory_id == memory_id)
        ]
        for cid in conf_ids:
            self._conflicts.pop(cid, None)

        if self._conn is not None:
            self._conn.execute("DELETE FROM memories WHERE id = ? AND project_id = ?", (memory_id, target_pid))
            self._conn.execute(
                "DELETE FROM edges WHERE project_id = ? AND (source = ? OR target = ?)",
                (target_pid, memory_id, memory_id),
            )
            self._conn.execute(
                "DELETE FROM conflicts WHERE project_id = ? AND (incoming_memory_id = ? OR existing_memory_id = ?)",
                (target_pid, memory_id, memory_id),
            )
            self._conn.commit()
        return mem

    def list_memories(
        self,
        statuses: Optional[set[MemoryStatus]] = None,
        subject: Optional[str] = None,
        project_id: Optional[str] = None,
    ) -> list[MemoryNode]:
        items = list(self._memories.values())
        if project_id is not None:
            items = [m for m in items if m.project_id == project_id]
        if statuses is not None:
            items = [m for m in items if m.status in statuses]
        if subject is not None:
            subj_norm = subject.strip().lower()
            items = [m for m in items if m.claim.subject == subj_norm]
        return sorted(items, key=lambda m: (m.temporal.valid_from, m.created_at))

    def save_source(self, source: SourceRecord) -> None:
        self._sources[source.id] = source
        if self._conn is not None:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO sources
                (id, project_id, user_id, role, trust_score, channel, raw_text, client_timestamp, server_timestamp, payload)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    source.id,
                    source.project_id,
                    source.user_id,
                    source.role,
                    source.trust_score,
                    source.channel,
                    source.raw_text,
                    source.client_timestamp.isoformat() if source.client_timestamp else None,
                    source.server_timestamp.isoformat(),
                    source.model_dump_json(),
                ),
            )
            self._conn.commit()

    def list_sources(self, project_id: Optional[str] = None) -> list[SourceRecord]:
        items = list(self._sources.values())
        if project_id is not None:
            items = [s for s in items if s.project_id == project_id]
        return sorted(items, key=lambda s: s.server_timestamp, reverse=True)

    def save_edge(self, edge: GraphEdge) -> None:
        """Insert or update a GraphEdge."""
        self._edges[edge.id] = edge
        if self._conn is not None:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO edges (id, project_id, source, target, relation, payload)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    edge.id,
                    edge.project_id,
                    edge.source,
                    edge.target,
                    edge.relation.value,
                    edge.model_dump_json(),
                ),
            )
            self._conn.commit()

    def list_edges(self, project_id: Optional[str] = None) -> list[GraphEdge]:
        items = list(self._edges.values())
        if project_id is not None:
            items = [e for e in items if e.project_id == project_id]
        return items

    def save_conflict(self, conflict: ConflictRecord) -> None:
        """Persist a conflict decision record."""
        self._conflicts[conflict.id] = conflict
        if self._conn is not None:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO conflicts (id, project_id, incoming_memory_id, existing_memory_id, action, payload)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    conflict.id,
                    conflict.project_id,
                    conflict.incoming_memory_id,
                    conflict.existing_memory_id,
                    conflict.action.value,
                    conflict.model_dump_json(),
                ),
            )
            self._conn.commit()

    def get_conflict(self, conflict_id: str, project_id: Optional[str] = None) -> Optional[ConflictRecord]:
        conf = self._conflicts.get(conflict_id)
        if conf and project_id is not None and conf.project_id != project_id:
            return None
        return conf

    def list_conflicts(self, project_id: Optional[str] = None) -> list[ConflictRecord]:
        items = list(self._conflicts.values())
        if project_id is not None:
            items = [c for c in items if c.project_id == project_id]
        return sorted(items, key=lambda c: c.timestamp)

    def save_audit_log(self, entry: AuditLogEntry) -> None:
        """Persist an audit log record."""
        self._audit_logs[entry.id] = entry
        if self._conn is not None:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO audit_log
                (id, project_id, user_id, memory_id, decision, verdict, rule_fired, timestamp, payload)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.id,
                    entry.project_id,
                    entry.user_id,
                    entry.memory_id,
                    entry.decision,
                    entry.verdict,
                    entry.rule_fired,
                    entry.timestamp.isoformat(),
                    entry.model_dump_json(),
                ),
            )
            self._conn.commit()

    def list_audit_log(self, project_id: Optional[str] = None) -> list[AuditLogEntry]:
        items = list(self._audit_logs.values())
        if project_id is not None:
            items = [a for a in items if a.project_id == project_id]
        return sorted(items, key=lambda a: a.timestamp, reverse=True)

    def save_chat_message(self, msg: ChatMessageRecord) -> None:
        self._chat_messages[msg.id] = msg
        if self._conn is not None:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO chat_messages (id, project_id, user_id, sender, created_at, payload)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    msg.id,
                    msg.project_id,
                    msg.user_id,
                    msg.sender,
                    msg.created_at.isoformat(),
                    msg.model_dump_json(),
                ),
            )
            self._conn.commit()

    def list_chat_messages(self, project_id: str) -> list[ChatMessageRecord]:
        items = [m for m in self._chat_messages.values() if m.project_id == project_id]
        return sorted(items, key=lambda m: m.created_at)

    def get_cached_registry(self, product: str) -> Optional[tuple[str, list[dict]]]:
        """Return (synced_at_iso, cycles) for a cached product in tech_registry if stored."""
        if self._conn is not None:
            row = self._conn.execute(
                "SELECT synced_at, payload FROM tech_registry WHERE product = ?",
                (product.lower(),),
            ).fetchone()
            if row:
                return row[0], json.loads(row[1])
        return None

    def save_cached_registry(self, product: str, synced_at_iso: str, cycles: list[dict]) -> None:
        """Persist synced endoflife.date cycle entries in SQLite."""
        if self._conn is not None:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO tech_registry (product, synced_at, payload)
                VALUES (?, ?, ?)
                """,
                (product.lower(), synced_at_iso, json.dumps(cycles)),
            )
            self._conn.commit()

    def clear(self, project_id: Optional[str] = None) -> None:
        """Remove stored memories, sources, edges, conflicts, audit logs, and chat (optionally scoped by project)."""
        if project_id is None:
            self._memories.clear()
            self._sources.clear()
            self._edges.clear()
            self._conflicts.clear()
            self._audit_logs.clear()
            self._chat_messages.clear()
            if self._conn is not None:
                for tbl in ("memories", "sources", "edges", "conflicts", "audit_log", "chat_messages"):
                    self._conn.execute(f"DELETE FROM {tbl}")
                self._conn.commit()
            return

        self._memories = {k: v for k, v in self._memories.items() if v.project_id != project_id}
        self._sources = {k: v for k, v in self._sources.items() if v.project_id != project_id}
        self._edges = {k: v for k, v in self._edges.items() if v.project_id != project_id}
        self._conflicts = {k: v for k, v in self._conflicts.items() if v.project_id != project_id}
        self._audit_logs = {k: v for k, v in self._audit_logs.items() if v.project_id != project_id}
        self._chat_messages = {k: v for k, v in self._chat_messages.items() if m_pid(v) != project_id}
        if self._conn is not None:
            for tbl in ("memories", "sources", "edges", "conflicts", "audit_log", "chat_messages"):
                self._conn.execute(f"DELETE FROM {tbl} WHERE project_id = ?", (project_id,))
            self._conn.commit()

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None


def m_pid(obj: ChatMessageRecord) -> str:
    return obj.project_id


class ProjectScopedStore:
    """Isolated project view over a shared MemoryStore so cross-project queries are impossible."""

    def __init__(self, root: MemoryStore, project_id: str) -> None:
        self.root = root
        self.project_id = project_id

    def save_memory(self, memory: MemoryNode) -> None:
        memory.project_id = self.project_id
        self.root.save_memory(memory)

    def get_memory(self, memory_id: str) -> Optional[MemoryNode]:
        return self.root.get_memory(memory_id, project_id=self.project_id)

    def delete_memory(self, memory_id: str) -> Optional[MemoryNode]:
        return self.root.delete_memory(memory_id, project_id=self.project_id)

    def list_memories(
        self,
        statuses: Optional[set[MemoryStatus]] = None,
        subject: Optional[str] = None,
    ) -> list[MemoryNode]:
        return self.root.list_memories(statuses=statuses, subject=subject, project_id=self.project_id)

    def save_source(self, source: SourceRecord) -> None:
        source.project_id = self.project_id
        self.root.save_source(source)

    def list_sources(self) -> list[SourceRecord]:
        return self.root.list_sources(project_id=self.project_id)

    def save_edge(self, edge: GraphEdge) -> None:
        edge.project_id = self.project_id
        self.root.save_edge(edge)

    def list_edges(self) -> list[GraphEdge]:
        return self.root.list_edges(project_id=self.project_id)

    def save_conflict(self, conflict: ConflictRecord) -> None:
        conflict.project_id = self.project_id
        self.root.save_conflict(conflict)

    def get_conflict(self, conflict_id: str) -> Optional[ConflictRecord]:
        return self.root.get_conflict(conflict_id, project_id=self.project_id)

    def list_conflicts(self) -> list[ConflictRecord]:
        return self.root.list_conflicts(project_id=self.project_id)

    def save_audit_log(self, entry: AuditLogEntry) -> None:
        entry.project_id = self.project_id
        self.root.save_audit_log(entry)

    def list_audit_log(self) -> list[AuditLogEntry]:
        return self.root.list_audit_log(project_id=self.project_id)

    def get_cached_registry(self, product: str) -> Optional[tuple[str, list[dict]]]:
        return self.root.get_cached_registry(product)

    def save_cached_registry(self, product: str, synced_at_iso: str, cycles: list[dict]) -> None:
        self.root.save_cached_registry(product, synced_at_iso, cycles)

    def clear(self) -> None:
        self.root.clear(project_id=self.project_id)
