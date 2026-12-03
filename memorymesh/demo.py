"""Intentionally conflicting demonstration dataset and runner for MemoryMesh."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from memorymesh.engine import MemoryMesh
from memorymesh.models import IngestResult, SourceType


def dt(year: int, month: int, day: int) -> datetime:
    return datetime(year, month, day, 12, 0, tzinfo=timezone.utc)


def populate_conflict_demo(mesh: MemoryMesh) -> list[IngestResult]:
    """Populate a MemoryMesh instance with a rich sequence of conflicting & contextual memories."""
    steps: list[IngestResult] = []

    # 1. Initial baseline infrastructure facts
    r1 = mesh.ingest(
        "Server A uses Python 3.10.",
        source_id="ci:deploy-2025-01",
        source_type=SourceType.CI_CD_PIPELINE,
        valid_from=dt(2025, 1, 15),
        evidence="Dockerfile.server-a@a19f02",
        tags=["infra", "python"],
    )
    steps.append(r1)

    r2 = mesh.ingest(
        "Server A uses PostgreSQL 15.",
        source_id="ops:inventory",
        source_type=SourceType.OFFICIAL_OPS_LOG,
        valid_from=dt(2025, 1, 20),
        evidence="ansible-facts-2025-01-20",
        tags=["infra", "database"],
    )
    steps.append(r2)

    # 2. Dependent service relying on Server A's Python 3.10 runtime
    r3 = mesh.ingest(
        "BillingService depends on Server A running Python 3.10.",
        source_id="docs:architecture-v1",
        source_type=SourceType.DOCUMENTATION,
        valid_from=dt(2025, 2, 1),
        depends_on=[r1.memory.id],
        tags=["service", "dependency"],
    )
    steps.append(r3)

    # 3. Temporal replacement (migration) -> Python 3.10 becomes historical, BillingService flagged impacted
    r4 = mesh.ingest(
        "Server A migrated to Python 3.12.",
        source_id="ci:deploy-2026-06",
        source_type=SourceType.CI_CD_PIPELINE,
        valid_from=dt(2026, 6, 1),
        evidence="github-actions#4821",
        tags=["infra", "python", "migration"],
    )
    steps.append(r4)

    # 4. Context-dependent coexistence (staging vs production)
    r5 = mesh.ingest(
        "AuthService rate limit is 100 req/min in staging.",
        source_id="ops:k8s-staging",
        source_type=SourceType.OFFICIAL_OPS_LOG,
        valid_from=dt(2026, 3, 10),
        tags=["auth", "config"],
    )
    steps.append(r5)

    r6 = mesh.ingest(
        "AuthService rate limit is 5000 req/min in production.",
        source_id="ops:k8s-prod",
        source_type=SourceType.OFFICIAL_OPS_LOG,
        valid_from=dt(2026, 3, 10),
        tags=["auth", "config"],
    )
    steps.append(r6)

    # 5. Refinement / Modification (qualifiers added + confidence boosted)
    r7 = mesh.ingest(
        "Database backup runs daily.",
        source_id="user:oncall-note",
        source_type=SourceType.USER_STATEMENT,
        valid_from=dt(2026, 4, 1),
        tags=["backup"],
    )
    steps.append(r7)

    r8 = mesh.ingest(
        "Database backup runs daily at 02:00 UTC with 30-day retention.",
        source_id="ops:backup-policy",
        source_type=SourceType.OFFICIAL_OPS_LOG,
        valid_from=dt(2026, 4, 5),
        evidence="terraform/backup.tf",
        tags=["backup", "policy"],
    )
    steps.append(r8)

    # 6. Intentional conflict: low-authority rumor contradicting verified runtime -> REJECT
    r9 = mesh.ingest(
        "Server A uses Python 3.8.",
        source_id="slack:random-rumor",
        source_type=SourceType.RUMOR,
        valid_from=dt(2026, 7, 1),
        evidence="unverified chat message",
        tags=["infra", "python"],
    )
    steps.append(r9)

    # 7. Intentional conflict: stale report predating the June 2026 migration -> REJECT
    r10 = mesh.ingest(
        "Server A uses Python 3.9.",
        source_id="user:old-ticket",
        source_type=SourceType.USER_STATEMENT,
        valid_from=dt(2025, 5, 1),
        evidence="legacy jira ticket #112",
        tags=["infra", "python"],
    )
    steps.append(r10)

    # 8. Ambiguous conflict: comparable-reliability sources disagree -> COEXIST as DISPUTED
    r11 = mesh.ingest(
        "CacheService TTL is 300 seconds.",
        source_id="api:telemetry-east",
        source_type=SourceType.THIRD_PARTY_API,
        valid_from=dt(2026, 8, 1),
        tags=["cache"],
    )
    steps.append(r11)

    r12 = mesh.ingest(
        "CacheService TTL is 60 seconds.",
        source_id="api:telemetry-west",
        source_type=SourceType.THIRD_PARTY_API,
        valid_from=dt(2026, 8, 1),
        tags=["cache"],
    )
    steps.append(r12)

    return steps


def run_demo_queries(mesh: MemoryMesh) -> dict[str, Any]:
    """Run representative temporal and context-aware queries against the populated demo mesh."""
    return {
        "current_python": mesh.query("What Python version does Server A use?"),
        "historical_python_2025": mesh.query(
            "What Python version does Server A use?",
            as_of=dt(2025, 3, 1),
        ),
        "auth_staging": mesh.query(
            "What is AuthService rate limit?",
            context={"environment": "staging"},
        ),
        "auth_production": mesh.query(
            "What is AuthService rate limit?",
            context={"environment": "production"},
        ),
        "cache_disputed": mesh.query("What is CacheService TTL?"),
        "billing_impacted": mesh.query("What does BillingService depend on?"),
    }
