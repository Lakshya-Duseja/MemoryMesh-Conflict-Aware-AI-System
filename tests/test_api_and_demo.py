"""Tests for the multi-user, project-based MemoryMesh API and core resolution engine."""

from datetime import timedelta
from pathlib import Path
import sqlite3

from fastapi.testclient import TestClient

from memorymesh.api import create_app
from memorymesh.demo import populate_conflict_demo, run_demo_queries
from memorymesh.engine import MemoryMesh
from memorymesh.models import DecisionAction, utc_now


def _auth_header(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_demo_covers_all_core_resolution_actions():
    mesh = MemoryMesh()
    results = populate_conflict_demo(mesh)
    actions = {r.action for r in results}
    assert DecisionAction.ADD in actions
    assert DecisionAction.REPLACE in actions
    assert DecisionAction.MODIFY in actions
    assert DecisionAction.COEXIST in actions
    assert DecisionAction.REJECT in actions

    queries = run_demo_queries(mesh)
    assert "3.12" in queries["current_python"].results[0].memory.content
    assert "3.10" in queries["historical_python_2025"].results[0].memory.content
    assert "100 req/min" in queries["auth_staging"].results[0].memory.content
    assert "5000 req/min" in queries["auth_production"].results[0].memory.content
    assert queries["billing_impacted"].results[0].memory.needs_review is True


def test_auth_protected_routes_and_project_isolation(tmp_path: Path):
    db_file = tmp_path / "mesh_multi.db"
    app = create_app(db_path=db_file)
    client = TestClient(app)

    # 1. Public SPA and server clock; protected routes return 401 when unauthenticated
    home = client.get("/")
    assert home.status_code == 200
    assert "MemoryMesh" in home.text

    clk = client.get("/api/health/clock").json()
    assert "server_time" in clk and "server_date" in clk and "server_display_date" in clk
    assert client.get("/api/projects").status_code == 401

    # Demo endpoints are removed
    assert client.post("/api/demo/reset").status_code == 404
    assert client.get("/api/auth/users").status_code == 404

    # 2. Signup, bcrypt hashing, duplicate email check, login, JWT validation
    s_alice = client.post(
        "/api/auth/signup",
        json={"name": "Alice Owner", "email": "alice@example.com", "password": "secret123"},
    )
    assert s_alice.status_code == 200
    alice_data = s_alice.json()
    alice_tok = alice_data["token"]
    alice_id = alice_data["user"]["id"]

    # Duplicate email rejected
    assert (
        client.post(
            "/api/auth/signup",
            json={"name": "Alice 2", "email": "alice@example.com", "password": "secret123"},
        ).status_code
        == 409
    )

    # Bad password -> 401, good password -> 200
    assert (
        client.post(
            "/api/auth/login",
            json={"email": "alice@example.com", "password": "wrong"},
        ).status_code
        == 401
    )
    login_ok = client.post(
        "/api/auth/login",
        json={"email": "alice@example.com", "password": "secret123"},
    )
    assert login_ok.status_code == 200
    assert client.get("/api/auth/me", headers=_auth_header(alice_tok)).json()["email"] == "alice@example.com"

    # Starts empty: Alice has 0 projects
    assert client.get("/api/projects", headers=_auth_header(alice_tok)).json() == []

    # 3. Create two isolated projects for Alice
    proj_a = client.post(
        "/api/projects",
        headers=_auth_header(alice_tok),
        json={"name": "Payments Core", "description": "Billing & Python services"},
    ).json()
    proj_b = client.post(
        "/api/projects",
        headers=_auth_header(alice_tok),
        json={"name": "Analytics", "description": "Spark & Kafka"},
    ).json()
    assert proj_a["role"] == "l1_executive"
    assert proj_a["title"] == "Founder"

    # Ingest in Project A must NOT leak into Project B; L1 rank must NOT blindly elevate trust to admin_override
    ing_a = client.post(
        f"/api/projects/{proj_a['id']}/memories/ingest",
        headers=_auth_header(alice_tok),
        json={
            "content": "Server A uses Python 3.10.",
            "source_type": "admin_override",  # must NOT grant blanket rank override from org hierarchy
            "reliability": 0.99,              # must be ignored; derived from evidence/track record
        },
    )
    assert ing_a.status_code == 200
    ing_a_json = ing_a.json()
    assert ing_a_json["verdict"] == "ACCEPTED"
    assert ing_a_json["memory"]["provenance"][0]["user_id"] == alice_id
    assert ing_a_json["memory"]["provenance"][0]["author"] == "Alice Owner"
    assert ing_a_json["memory"]["provenance"][0]["source_type"] == "user_statement"
    assert ing_a_json["memory"]["provenance"][0]["reliability"] == 0.72

    assert client.get(f"/api/projects/{proj_b['id']}/summary", headers=_auth_header(alice_tok)).json()["total_memories"] == 0
    q_b = client.post(
        f"/api/projects/{proj_b['id']}/query",
        headers=_auth_header(alice_tok),
        json={"query": "What Python version does Server A use?"},
    ).json()
    assert q_b["results"] == []

    # 4. Invite unregistered email -> "User must sign up first"
    inv_missing = client.post(
        f"/api/projects/{proj_a['id']}/members",
        headers=_auth_header(alice_tok),
        json={"email": "nobody@example.com", "role": "l3_employee"},
    )
    assert inv_missing.status_code == 404
    assert inv_missing.json()["detail"] == "User must sign up first"

    # Sign up Bob (L2 Manager), Carol (L3 Employee), Dave (L4 Intern)
    bob_tok = client.post(
        "/api/auth/signup",
        json={"name": "Bob Manager", "email": "bob@example.com", "password": "pass123"},
    ).json()["token"]
    carol_tok = client.post(
        "/api/auth/signup",
        json={"name": "Carol Dev", "email": "carol@example.com", "password": "pass123"},
    ).json()["token"]
    dave_tok = client.post(
        "/api/auth/signup",
        json={"name": "Dave Intern", "email": "dave@example.com", "password": "pass123"},
    ).json()["token"]

    # Non-member cannot access Project A
    assert client.get(f"/api/projects/{proj_a['id']}/graph", headers=_auth_header(bob_tok)).status_code == 403

    # L1 Executive assigns Bob (L2 Manager · Engineering Manager), Carol (L3 Employee), Dave (L4 Intern)
    assert (
        client.post(
            f"/api/projects/{proj_a['id']}/members",
            headers=_auth_header(alice_tok),
            json={"email": "bob@example.com", "role": "l2_manager", "title": "Engineering Manager"},
        ).status_code
        == 200
    )
    carol_member = client.post(
        f"/api/projects/{proj_a['id']}/members",
        headers=_auth_header(alice_tok),
        json={"email": "carol@example.com", "role": "l3_employee", "title": "Software Developer"},
    ).json()
    dave_member = client.post(
        f"/api/projects/{proj_a['id']}/members",
        headers=_auth_header(alice_tok),
        json={"email": "dave@example.com", "role": "l4_intern", "title": "Developer Intern"},
    ).json()

    # Bob (shared) sees Payments Core in his dashboard as L2 Manager
    bob_projects = client.get("/api/projects", headers=_auth_header(bob_tok)).json()
    assert [p["id"] for p in bob_projects] == [proj_a["id"]]
    assert bob_projects[0]["role"] == "l2_manager"
    assert bob_projects[0]["title"] == "Engineering Manager"

    # 5. L4 Intern CAN query & ingest facts (all org tiers contribute), while organizational authority stays gated
    dave_q_chat = client.post(
        f"/api/projects/{proj_a['id']}/chat",
        headers=_auth_header(dave_tok),
        json={"message": "What Python does Server A use?"},
    )
    assert dave_q_chat.status_code == 200
    assert "3.10" in dave_q_chat.json()["assistant_message"]["payload"]["answer"]

    dave_ing = client.post(
        f"/api/projects/{proj_a['id']}/memories/ingest",
        headers=_auth_header(dave_tok),
        json={"content": "StagingDB uses Postgres 16."},
    )
    assert dave_ing.status_code == 200 and dave_ing.json()["verdict"] == "ACCEPTED"

    # 6. Chat statement -> /ingest with dependency warning + gatekeepers (future date & 3.17 rejected)
    dep_res = client.post(
        f"/api/projects/{proj_a['id']}/memories/ingest",
        headers=_auth_header(alice_tok),
        json={"content": "BillingService depends on Server A running Python 3.10."},
    )
    assert dep_res.status_code == 200

    chat_upgrade = client.post(
        f"/api/projects/{proj_a['id']}/chat",
        headers=_auth_header(bob_tok),
        json={"message": "Server A migrated to Python 3.12."},
    )
    assert chat_upgrade.status_code == 200
    cu_data = chat_upgrade.json()
    assert cu_data["mode"] == "ingest"
    assert cu_data["assistant_message"]["payload"]["verdict"] == "REPLACED"
    assert cu_data["assistant_message"]["payload"]["provenance"][0]["author"] == "Bob Manager"
    assert any("BillingService" in w for w in cu_data["assistant_message"]["payload"]["dependency_warnings"])

    # Future date rejection + Python 3.17 rejection as Carol
    tomorrow = (utc_now() + timedelta(days=1)).date().isoformat()
    rej_fut = client.post(
        f"/api/projects/{proj_a['id']}/memories/ingest",
        headers=_auth_header(carol_tok),
        json={
            "content": f"Server A migrated to Python 3.13 on {tomorrow}.",
            "valid_from": f"{tomorrow}T12:00:00Z",
            "tense": "past",
        },
    ).json()
    assert rej_fut["verdict"] == "REJECTED"
    assert "Future-dated" in rej_fut["rationale"]

    rej_317 = client.post(
        f"/api/projects/{proj_a['id']}/memories/ingest",
        headers=_auth_header(carol_tok),
        json={"content": "Server A uses Python 3.17."},
    ).json()
    assert rej_317["verdict"] == "REJECTED"

    # 7. Equal-trust dispute + role-gated conflict resolution (Member denied, Lead allowed)
    # Use a fresh member (Eve) + Dan vs Carol? Carol has penalties, so sign up Eve & Dan as members!
    eve_tok = client.post(
        "/api/auth/signup",
        json={"name": "Eve Member", "email": "eve@example.com", "password": "pass123"},
    ).json()["token"]
    dan_tok = client.post(
        "/api/auth/signup",
        json={"name": "Dan Member", "email": "dan@example.com", "password": "pass123"},
    ).json()["token"]
    client.post(
        f"/api/projects/{proj_a['id']}/members",
        headers=_auth_header(alice_tok),
        json={"email": "eve@example.com", "role": "l3_employee"},
    )
    client.post(
        f"/api/projects/{proj_a['id']}/members",
        headers=_auth_header(alice_tok),
        json={"email": "dan@example.com", "role": "l3_employee"},
    )
    client.post(
        f"/api/projects/{proj_a['id']}/memories/ingest",
        headers=_auth_header(dan_tok),
        json={"content": "CacheService TTL is 300 seconds."},
    )
    disp = client.post(
        f"/api/projects/{proj_a['id']}/memories/ingest",
        headers=_auth_header(eve_tok),
        json={"content": "CacheService TTL is 60 seconds."},
    ).json()
    assert disp["verdict"] == "DISPUTED"
    conf_id = disp["conflicts"][0]["id"]

    # L3 Employee & L4 Intern cannot resolve disputes
    assert (
        client.post(
            f"/api/projects/{proj_a['id']}/conflicts/{conf_id}/resolve",
            headers=_auth_header(eve_tok),
            json={"resolution": "accept_incoming"},
        ).status_code
        == 403
    )
    assert (
        client.post(
            f"/api/projects/{proj_a['id']}/conflicts/{conf_id}/resolve",
            headers=_auth_header(dave_tok),
            json={"resolution": "accept_incoming"},
        ).status_code
        == 403
    )

    # L2 Manager CAN resolve disputes
    resolved = client.post(
        f"/api/projects/{proj_a['id']}/conflicts/{conf_id}/resolve",
        headers=_auth_header(bob_tok),
        json={"resolution": "accept_incoming"},
    )
    assert resolved.status_code == 200
    assert "[RESOLVED by Bob Manager (L2 Manager)]" in resolved.json()["rationale"]

    # Audit log & chat history are populated for Project A, still empty for Project B
    audit_a = client.get(f"/api/projects/{proj_a['id']}/audit-log", headers=_auth_header(alice_tok)).json()
    assert len(audit_a) >= 6
    assert client.get(f"/api/projects/{proj_b['id']}/audit-log", headers=_auth_header(alice_tok)).json() == []
    assert len(client.get(f"/api/projects/{proj_a['id']}/chat", headers=_auth_header(alice_tok)).json()) >= 4

    # 8. Only L1 Executive can change org roles/titles and remove members; L2 Manager cannot
    assert (
        client.patch(
            f"/api/projects/{proj_a['id']}/members/{carol_member['user_id']}",
            headers=_auth_header(bob_tok),
            json={"role": "l4_intern"},
        ).status_code
        == 403
    )
    upd = client.patch(
        f"/api/projects/{proj_a['id']}/members/{carol_member['user_id']}",
        headers=_auth_header(alice_tok),
        json={"role": "l2_manager", "title": "Team Lead"},
    )
    assert upd.status_code == 200
    assert upd.json()["role"] == "l2_manager"
    assert upd.json()["title"] == "Team Lead"

    rm = client.delete(
        f"/api/projects/{proj_a['id']}/members/{dave_member['user_id']}",
        headers=_auth_header(alice_tok),
    )
    assert rm.status_code == 200
    assert client.get(f"/api/projects/{proj_a['id']}/graph", headers=_auth_header(dave_tok)).status_code == 403

    # 9. Verify SQLite tables & bcrypt hash exist directly on disk
    conn = sqlite3.connect(str(db_file))
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    assert {"users", "projects", "project_members", "project_invitations", "memories", "sources", "edges", "audit_log", "chat_messages"}.issubset(tables)
    pw_hash = conn.execute("SELECT password_hash FROM users WHERE email = 'alice@example.com'").fetchone()[0]
    assert pw_hash.startswith("$2")
    conn.close()


def test_shareable_invite_links(tmp_path: Path):
    db_file = tmp_path / "invite_links.db"
    client = TestClient(create_app(db_path=db_file))

    owner_tok = client.post(
        "/api/auth/signup",
        json={"name": "Owner Alice", "email": "alice@org.com", "password": "pass123"},
    ).json()["token"]
    proj = client.post(
        "/api/projects",
        headers=_auth_header(owner_tok),
        json={"name": "Cloud Mesh", "description": "Production Kubernetes"},
    ).json()

    # L1 Executive can create invite links; email-locked link generates URL
    inv_resp = client.post(
        f"/api/projects/{proj['id']}/invitations",
        headers=_auth_header(owner_tok),
        json={"email": "newdev@org.com", "role": "l2_manager", "title": "Project Manager"},
    )
    assert inv_resp.status_code == 200
    tok = inv_resp.json()["invitation"]["token"]
    assert inv_resp.json()["invite_path"] == f"/?invite={tok}"

    # Public preview shows project & inviter without requiring auth
    prev = client.get(f"/api/invitations/{tok}")
    assert prev.status_code == 200
    assert prev.json()["project_name"] == "Cloud Mesh"
    assert prev.json()["role"] == "l2_manager"
    assert prev.json()["email"] == "newdev@org.com"

    # Wrong user email cannot hijack an email-locked invite link
    wrong_tok = client.post(
        f"/api/auth/signup",
        json={"name": "Wrong User", "email": "other@org.com", "password": "pass123"},
    ).json()["token"]
    assert client.post(f"/api/invitations/{tok}/accept", headers=_auth_header(wrong_tok)).status_code == 403

    # Intended teammate signs up and accepts link -> becomes L2 Manager automatically
    dev_tok = client.post(
        "/api/auth/signup",
        json={"name": "New Dev", "email": "newdev@org.com", "password": "pass123"},
    ).json()["token"]
    accepted = client.post(f"/api/invitations/{tok}/accept", headers=_auth_header(dev_tok))
    assert accepted.status_code == 200
    assert accepted.json()["id"] == proj["id"]
    assert accepted.json()["role"] == "l2_manager"

    # Single-use token cannot be reused (410 Gone)
    assert client.post(f"/api/invitations/{tok}/accept", headers=_auth_header(dev_tok)).status_code == 410

    # Open link (no email restriction) works for anyone and can be revoked
    open_inv = client.post(
        f"/api/projects/{proj['id']}/invitations",
        headers=_auth_header(owner_tok),
        json={"role": "l4_intern"},
    ).json()["invitation"]["token"]
    assert client.post(f"/api/invitations/{open_inv}/accept", headers=_auth_header(wrong_tok)).status_code == 200

    rev_inv = client.post(
        f"/api/projects/{proj['id']}/invitations",
        headers=_auth_header(owner_tok),
        json={"role": "l3_employee"},
    ).json()["invitation"]["token"]
    assert client.delete(f"/api/projects/{proj['id']}/invitations/{rev_inv}", headers=_auth_header(owner_tok)).status_code == 200
    assert client.get(f"/api/invitations/{rev_inv}").status_code == 404


def test_latest_python_resolution_and_natural_chat_query(tmp_path: Path):
    client = TestClient(create_app(db_path=tmp_path / "chat_latest.db"))
    tok = client.post(
        "/api/auth/signup",
        json={"name": "Dev User", "email": "dev@org.com", "password": "pass123"},
    ).json()["token"]
    pid = client.post(
        "/api/projects",
        headers=_auth_header(tok),
        json={"name": "Runtime Chat", "description": ""},
    ).json()["id"]

    ing = client.post(
        f"/api/projects/{pid}/memories/ingest",
        headers=_auth_header(tok),
        json={"content": "we use latest python in running"},
    )
    assert ing.status_code == 200
    ing_json = ing.json()
    assert ing_json["verdict"] == "ACCEPTED"
    assert ing_json["memory"]["claim"]["attribute"] == "runtime:python"
    assert ing_json["memory"]["claim"]["value"] == "3.15"
    assert "3.15" in ing_json["rationale"]

    chat_q = client.post(
        f"/api/projects/{pid}/chat",
        headers=_auth_header(tok),
        json={"message": "what version of python we are using"},
    )
    assert chat_q.status_code == 200
    c_json = chat_q.json()
    assert c_json["mode"] == "query"
    assert "3.15" in c_json["assistant_message"]["payload"]["answer"]


def test_continuity_across_restarts_and_login_state(tmp_path: Path):
    db_file = tmp_path / "continuity.db"

    # Session 1: register user, create project, ingest fact, save last open tab/project
    app1 = create_app(db_path=db_file)
    c1 = TestClient(app1)
    reg = c1.post(
        "/api/auth/signup",
        json={"name": "Priya", "email": "priya@team.dev", "password": "secret123"},
    ).json()
    tok1 = reg["token"]
    pid = c1.post(
        "/api/projects",
        headers=_auth_header(tok1),
        json={"name": "Infra Mesh", "description": "Persistent workspace"},
    ).json()["id"]
    c1.post(
        f"/api/projects/{pid}/memories/ingest",
        headers=_auth_header(tok1),
        json={"content": "Server A uses Python 3.12."},
    )
    st = c1.patch(
        "/api/auth/state",
        headers=_auth_header(tok1),
        json={"last_project_id": pid, "last_tab": "graph"},
    )
    assert st.status_code == 200
    assert st.json()["last_project_id"] == pid
    assert st.json()["last_tab"] == "graph"
    app1.state.store.close()

    # Session 2 (simulated server restart against same SQLite DB): login resumes exact project & tab + memories
    app2 = create_app(db_path=db_file)
    c2 = TestClient(app2)
    login = c2.post(
        "/api/auth/login",
        json={"email": "priya@team.dev", "password": "secret123"},
    )
    assert login.status_code == 200
    l_json = login.json()
    assert l_json["user"]["last_project_id"] == pid
    assert l_json["user"]["last_tab"] == "graph"

    mems = c2.get(f"/api/projects/{pid}/memories", headers=_auth_header(l_json["token"])).json()
    assert len(mems) == 1
    assert "3.12" in mems[0]["content"]
    app2.state.store.close()


def test_assistant_team_contributor_questions_and_hierarchy(tmp_path: Path):
    client = TestClient(create_app(db_path=tmp_path / "assistant_team.db"))

    alice_tok = client.post(
        "/api/auth/signup",
        json={"name": "Alice Owner", "email": "alice@team.io", "password": "pass123"},
    ).json()["token"]
    sam_res = client.post(
        "/api/auth/signup",
        json={"name": "Sam Collaborator", "email": "sam@team.io", "password": "pass123"},
    ).json()
    sam_tok = sam_res["token"]

    proj = client.post(
        "/api/projects",
        headers=_auth_header(alice_tok),
        json={"name": "Platform Core", "description": "Core runtime & services"},
    ).json()
    assert proj["role"] == "l1_executive"
    assert proj["title"] == "Founder"

    # Inviting via default form/link assigns L3 Employee role; non-L1 members cannot invite or assign roles
    inv_link = client.post(
        f"/api/projects/{proj['id']}/invitations",
        headers=_auth_header(alice_tok),
        json={"email": "sam@team.io"},
    ).json()["invitation"]["token"]
    joined = client.post(f"/api/invitations/{inv_link}/accept", headers=_auth_header(sam_tok)).json()
    assert joined["role"] == "l3_employee"
    assert joined["title"] == "Software Developer"

    # Sam (L3 Employee) cannot promote himself or invite others
    assert (
        client.post(
            f"/api/projects/{proj['id']}/members",
            headers=_auth_header(sam_tok),
            json={"email": "alice@team.io"},
        ).status_code
        == 403
    )
    assert (
        client.patch(
            f"/api/projects/{proj['id']}/members/{sam_res['user']['id']}",
            headers=_auth_header(sam_tok),
            json={"role": "l2_manager"},
        ).status_code
        == 403
    )

    # Alice adds initial stack; Sam proposes a migration + new cache rule
    client.post(
        f"/api/projects/{proj['id']}/memories/ingest",
        headers=_auth_header(alice_tok),
        json={"content": "Server A uses Python 3.10."},
    )
    client.post(
        f"/api/projects/{proj['id']}/memories/ingest",
        headers=_auth_header(alice_tok),
        json={"content": "BillingService depends on Server A running Python 3.10."},
    )
    client.post(
        f"/api/projects/{proj['id']}/memories/ingest",
        headers=_auth_header(sam_tok),
        json={"content": "Server A migrated to Python 3.12."},
    )
    client.post(
        f"/api/projects/{proj['id']}/memories/ingest",
        headers=_auth_header(sam_tok),
        json={"content": "CacheService TTL is 300 seconds."},
    )

    # 1. Ask chatbot who the latest addition to the team is
    q1 = client.post(
        f"/api/projects/{proj['id']}/chat",
        headers=_auth_header(alice_tok),
        json={"message": "who is the latest addition to our team for the project this app is maintaining"},
    )
    assert q1.status_code == 200
    a1 = q1.json()["assistant_message"]["payload"]["answer"]
    assert "Sam Collaborator" in a1
    assert "L3 Employee" in a1

    # 2. Follow-up with pronoun ("this guy right here proposed which changes and what does he bring...")
    q2 = client.post(
        f"/api/projects/{proj['id']}/chat",
        headers=_auth_header(alice_tok),
        json={"message": "this guy right here proposed which changes and what does he bring to the project"},
    )
    assert q2.status_code == 200
    assert q2.json()["mode"] == "query"
    a2 = q2.json()["assistant_message"]["payload"]["answer"]
    assert "Sam Collaborator" in a2
    assert "Python 3.12" in a2
    assert "CacheService TTL is 300 seconds" in a2

    # 3. Ask explicitly about team hierarchy
    q3 = client.post(
        f"/api/projects/{proj['id']}/chat",
        headers=_auth_header(sam_tok),
        json={"message": "who are the team members in this project?"},
    )
    assert q3.status_code == 200
    a3 = q3.json()["assistant_message"]["payload"]["answer"]
    assert "L1 Executive: Alice Owner [Founder]" in a3
    assert "L3 Employee: Sam Collaborator [Software Developer]" in a3


def test_org_hierarchy_does_not_override_factual_evidence(tmp_path: Path):
    """CTO (L1 Executive) statement vs Developer (L3 Employee) official deployment log:
    evidence reliability, timestamp, and context decide factual truth, never org rank."""
    client = TestClient(create_app(db_path=tmp_path / "evidence_truth.db"))
    cto_res = client.post(
        "/api/auth/signup",
        json={"name": "Maya CTO", "email": "cto@corp.io", "password": "pass123"},
    ).json()
    dev_res = client.post(
        "/api/auth/signup",
        json={"name": "Devendra Engineer", "email": "dev@corp.io", "password": "pass123"},
    ).json()
    cto_tok = cto_res["token"]
    dev_tok = dev_res["token"]

    # Scenario A: CTO (L1) makes an unverified statement first, then Developer (L3) provides an official deployment log.
    proj_a = client.post(
        "/api/projects",
        headers=_auth_header(cto_tok),
        json={"name": "Prod Evidence A", "description": ""},
    ).json()
    client.patch(
        f"/api/projects/{proj_a['id']}/members/{cto_res['user']['id']}",
        headers=_auth_header(cto_tok),
        json={"role": "l1_executive", "title": "CTO"},
    )
    client.post(
        f"/api/projects/{proj_a['id']}/members",
        headers=_auth_header(cto_tok),
        json={"email": "dev@corp.io", "role": "l3_employee", "title": "Software Developer"},
    )

    cto_claim = client.post(
        f"/api/projects/{proj_a['id']}/memories/ingest",
        headers=_auth_header(cto_tok),
        json={"content": "Production uses Python 3.14."},
    ).json()
    assert cto_claim["verdict"] == "ACCEPTED"
    assert cto_claim["memory"]["provenance"][0]["source_type"] == "user_statement"
    assert cto_claim["memory"]["provenance"][0]["reliability"] == 0.72

    dev_log = client.post(
        f"/api/projects/{proj_a['id']}/memories/ingest",
        headers=_auth_header(dev_tok),
        json={
            "content": "Official deployment log shows production uses Python 3.12.",
            "source_type": "official_ops_log",
            "evidence": "deploy-prod-2026-12-03.log",
        },
    ).json()
    assert dev_log["verdict"] == "REPLACED"
    assert dev_log["memory"]["claim"]["value"] == "3.12"
    assert dev_log["memory"]["provenance"][0]["source_type"] == "official_ops_log"
    assert dev_log["memory"]["provenance"][0]["reliability"] == 0.95

    ans_a = client.post(
        f"/api/projects/{proj_a['id']}/chat",
        headers=_auth_header(cto_tok),
        json={"message": "What Python version does production use?"},
    ).json()["assistant_message"]["payload"]["answer"]
    assert "3.12" in ans_a

    # Scenario B: Developer (L3) submits official deployment log first, then CTO (L1) claims Python 3.14 verbally.
    proj_b = client.post(
        "/api/projects",
        headers=_auth_header(cto_tok),
        json={"name": "Prod Evidence B", "description": ""},
    ).json()
    client.post(
        f"/api/projects/{proj_b['id']}/members",
        headers=_auth_header(cto_tok),
        json={"email": "dev@corp.io", "role": "l3_employee", "title": "Software Developer"},
    )
    dev_first = client.post(
        f"/api/projects/{proj_b['id']}/memories/ingest",
        headers=_auth_header(dev_tok),
        json={
            "content": "Official deployment log shows production uses Python 3.12.",
            "source_type": "official_ops_log",
            "evidence": "deploy-prod-2026-12-03.log",
        },
    ).json()
    assert dev_first["verdict"] == "ACCEPTED"

    cto_later = client.post(
        f"/api/projects/{proj_b['id']}/memories/ingest",
        headers=_auth_header(cto_tok),
        json={"content": "Production uses Python 3.14."},
    ).json()
    assert cto_later["verdict"] in ("DISPUTED", "REJECTED")

    ans_b = client.post(
        f"/api/projects/{proj_b['id']}/chat",
        headers=_auth_header(dev_tok),
        json={"message": "What Python version does production use?"},
    ).json()["assistant_message"]["payload"]["answer"]
    assert "3.12" in ans_b


def test_latest_memory_question_not_ingested(tmp_path: Path):
    client = TestClient(create_app(db_path=tmp_path / "latest_mem_q.db"))
    tok = client.post(
        "/api/auth/signup",
        json={"name": "Lakshya User", "email": "l@corp.io", "password": "pass123"},
    ).json()["token"]
    pid = client.post(
        "/api/projects",
        headers=_auth_header(tok),
        json={"name": "Ops Tracker", "description": ""},
    ).json()["id"]

    client.post(
        f"/api/projects/{pid}/memories/ingest",
        headers=_auth_header(tok),
        json={"content": "Gateway runs Redis 7.4."},
    )
    before_count = client.get(f"/api/projects/{pid}/summary", headers=_auth_header(tok)).json()["total_memories"]

    # Exact user phrasing: "whats" without apostrophe, no question mark, typo "injested"
    resp = client.post(
        f"/api/projects/{pid}/chat",
        headers=_auth_header(tok),
        json={"message": "whats the latest memory injested"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["mode"] == "query"
    assert "Gateway runs Redis 7.4." in data["assistant_message"]["payload"]["answer"]

    # Must NOT have ingested the question as a memory
    after_count = client.get(f"/api/projects/{pid}/summary", headers=_auth_header(tok)).json()["total_memories"]
    assert after_count == before_count

    # Hardware/RAM statement containing "latest memory usage" still routes to ingest
    mem_stmt = client.post(
        f"/api/projects/{pid}/chat",
        headers=_auth_header(tok),
        json={"message": "Server A latest memory usage is 16GB."},
    )
    assert mem_stmt.status_code == 200
    assert mem_stmt.json()["mode"] == "ingest"


def test_delete_memory_restores_prior_and_checks_permissions(tmp_path: Path):
    db_file = tmp_path / "delete_mem.db"
    client = TestClient(create_app(db_path=db_file))
    exec_tok = client.post(
        "/api/auth/signup",
        json={"name": "Exec One", "email": "exec@corp.io", "password": "pass123"},
    ).json()["token"]
    dev_tok = client.post(
        "/api/auth/signup",
        json={"name": "Dev Two", "email": "dev@corp.io", "password": "pass123"},
    ).json()["token"]
    intern_tok = client.post(
        "/api/auth/signup",
        json={"name": "Intern Three", "email": "intern@corp.io", "password": "pass123"},
    ).json()["token"]

    pid = client.post(
        "/api/projects",
        headers=_auth_header(exec_tok),
        json={"name": "Cleanup Demo", "description": ""},
    ).json()["id"]
    client.post(
        f"/api/projects/{pid}/members",
        headers=_auth_header(exec_tok),
        json={"email": "dev@corp.io", "role": "l3_employee"},
    )
    client.post(
        f"/api/projects/{pid}/members",
        headers=_auth_header(exec_tok),
        json={"email": "intern@corp.io", "role": "l4_intern"},
    )

    m1 = client.post(
        f"/api/projects/{pid}/memories/ingest",
        headers=_auth_header(exec_tok),
        json={"content": "Server A uses Python 3.10."},
    ).json()["memory"]
    m2 = client.post(
        f"/api/projects/{pid}/memories/ingest",
        headers=_auth_header(dev_tok),
        json={"content": "Server A migrated to Python 3.12."},
    ).json()["memory"]

    # L4 Intern cannot delete Exec's or Dev's memory
    assert client.delete(f"/api/projects/{pid}/memories/{m2['id']}", headers=_auth_header(intern_tok)).status_code == 403

    # Original author (Dev) CAN delete their own memory m2; prior m1 restores to current
    del_res = client.delete(f"/api/projects/{pid}/memories/{m2['id']}", headers=_auth_header(dev_tok))
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] == m2["id"]
    assert m1["id"] in del_res.json()["restored_memory_ids"]

    q = client.post(
        f"/api/projects/{pid}/chat",
        headers=_auth_header(exec_tok),
        json={"message": "What Python version does Server A use?"},
    ).json()
    assert "3.10" in q["assistant_message"]["payload"]["answer"]

    # L4 Intern CAN delete their own accidental memory, and deletion persists across restart
    m3 = client.post(
        f"/api/projects/{pid}/memories/ingest",
        headers=_auth_header(intern_tok),
        json={"content": "TempService uses Redis 7.4."},
    ).json()["memory"]
    assert client.delete(f"/api/projects/{pid}/memories/{m3['id']}", headers=_auth_header(intern_tok)).status_code == 200

    restarted = TestClient(create_app(db_path=db_file))
    mems = restarted.get(f"/api/projects/{pid}/memories", headers=_auth_header(exec_tok)).json()
    assert [m["id"] for m in mems] == [m1["id"]]
    audits = restarted.get(f"/api/projects/{pid}/audit-log", headers=_auth_header(exec_tok)).json()
    assert any(a["verdict"] == "DELETED" and a["memory_id"] == m3["id"] for a in audits)
