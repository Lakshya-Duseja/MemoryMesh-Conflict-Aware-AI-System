"""Typer + Rich CLI for MemoryMesh."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Optional

import typer
import uvicorn
from dateutil import parser as dateutil_parser
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from memorymesh.demo import populate_conflict_demo, run_demo_queries
from memorymesh.engine import MemoryMesh
from memorymesh.models import DecisionAction, MemoryStatus, SourceType


app = typer.Typer(
    name="memorymesh",
    help="MemoryMesh: Conflict-Aware Long-Term AI Memory CLI",
    no_args_is_help=True,
)
console = Console()

_ACTION_COLORS = {
    DecisionAction.ADD: "cyan",
    DecisionAction.REPLACE: "yellow",
    DecisionAction.MODIFY: "green",
    DecisionAction.COEXIST: "magenta",
    DecisionAction.REJECT: "red",
}

_STATUS_COLORS = {
    MemoryStatus.CURRENT: "bold green",
    MemoryStatus.SCHEDULED: "bold blue",
    MemoryStatus.HISTORICAL: "dim white",
    MemoryStatus.DISPUTED: "bold magenta",
    MemoryStatus.PENDING_VERIFICATION: "bold yellow",
    MemoryStatus.REJECTED: "bold red",
}


def _parse_context(pairs: list[str]) -> dict[str, str]:
    ctx: dict[str, str] = {}
    for item in pairs:
        if "=" in item:
            k, v = item.split("=", 1)
            ctx[k.strip().lower()] = v.strip().lower()
    return ctx


@app.command()
def demo() -> None:
    """Run the built-in demonstration with intentionally conflicting memories."""
    mesh = MemoryMesh()
    console.print(
        Panel.fit(
            "[bold cyan]MemoryMesh[/bold cyan] — Conflict-Aware Long-Term AI Memory Demo\n"
            "Demonstrating REPLACE, MODIFY, COEXIST, REJECT, Temporal Queries, Provenance & Dependencies",
            border_style="cyan",
        )
    )

    results = populate_conflict_demo(mesh)

    ingest_table = Table(title="Ingestion & Contradiction Resolution Log", box=box.ROUNDED, show_lines=True)
    ingest_table.add_column("#", style="dim", width=3)
    ingest_table.add_column("Action", width=9)
    ingest_table.add_column("Incoming Claim", max_width=40)
    ingest_table.add_column("Source", max_width=22)
    ingest_table.add_column("Conf", width=5)
    ingest_table.add_column("Resolution Rationale", max_width=52)

    for idx, res in enumerate(results, start=1):
        color = _ACTION_COLORS[res.action]
        src = res.memory.primary_source
        src_label = f"{src.source_id}\n({src.source_type.value})" if src else "-"
        ingest_table.add_row(
            str(idx),
            f"[{color}]{res.action.value.upper()}[/{color}]",
            res.memory.content,
            src_label,
            f"{res.memory.confidence:.2f}",
            res.rationale,
        )
    console.print(ingest_table)

    # Show Memory State Table
    mem_table = Table(title="Final Memory Graph Nodes", box=box.ROUNDED, show_lines=True)
    mem_table.add_column("ID", style="dim", width=14)
    mem_table.add_column("Status", width=12)
    mem_table.add_column("Claim", max_width=38)
    mem_table.add_column("Context", max_width=18)
    mem_table.add_column("Valid Window", max_width=24)
    mem_table.add_column("Conf", width=5)
    mem_table.add_column("Flags / Notes", max_width=30)

    for mem in mesh.timeline():
        st_color = _STATUS_COLORS[mem.status]
        vf = mem.temporal.valid_from.strftime("%Y-%m-%d")
        vt = mem.temporal.valid_to.strftime("%Y-%m-%d") if mem.temporal.valid_to else "present"
        flags = []
        if mem.needs_review:
            flags.append("[bold yellow]NEEDS_REVIEW[/bold yellow]")
        if mem.superseded_by:
            flags.append(f"superseded_by={mem.superseded_by}")
        if mem.modified_by:
            flags.append(f"modified_by={mem.modified_by}")
        if mem.rejected_reason:
            flags.append("rejected")
        mem_table.add_row(
            mem.id,
            f"[{st_color}]{mem.status.value.upper()}[/{st_color}]",
            mem.content,
            json.dumps(mem.context) if mem.context else "global",
            f"{vf} -> {vt}",
            f"{mem.confidence:.2f}",
            "\n".join(flags) if flags else "-",
        )
    console.print(mem_table)

    # Show Retrieval Queries
    queries = run_demo_queries(mesh)
    q_table = Table(title="Temporal & Context-Aware Retrieval Results", box=box.ROUNDED, show_lines=True)
    q_table.add_column("Scenario", width=22)
    q_table.add_column("Query / Filter", max_width=34)
    q_table.add_column("Top Match", max_width=40)
    q_table.add_column("Score / Warnings", max_width=36)

    for name, resp in queries.items():
        top = resp.results[0] if resp.results else None
        top_text = f"[{top.memory.status.value}] {top.memory.content}" if top else "None"
        warn_text = "\n".join(resp.warnings) if resp.warnings else (top.context_notes if top else "-")
        q_filter = f"{resp.query}\nctx={resp.target_context or '{}'} as_of={resp.as_of.strftime('%Y-%m-%d')}"
        q_table.add_row(
            name,
            q_filter,
            top_text,
            f"score={top.combined_score:.2f}\n{warn_text}" if top else warn_text,
        )
    console.print(q_table)
    console.print(f"\n[bold]Summary:[/bold] {json.dumps(mesh.summary())}")


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Host interface to bind"),
    port: int = typer.Option(8000, help="Port to listen on"),
    db_path: str = typer.Option("memorymesh.db", help="SQLite DB path for persistent users, projects, and memories"),
) -> None:
    """Launch the interactive MemoryMesh web dashboard and REST API."""
    from memorymesh.api import create_app

    web_app = create_app(db_path=db_path)
    console.print(f"[bold green]Starting MemoryMesh Dashboard[/bold green] at http://{host}:{port}")
    uvicorn.run(web_app, host=host, port=port)


@app.command()
def ingest(
    content: str = typer.Argument(..., help="Memory claim text"),
    db_path: str = typer.Option("memorymesh.db", help="SQLite DB path"),
    source_id: str = typer.Option("cli:user", help="Source identifier"),
    source_type: SourceType = typer.Option(SourceType.USER_STATEMENT, help="Source type"),
    context: list[str] = typer.Option([], "--context", "-c", help="Context key=value pairs"),
    valid_from: Optional[str] = typer.Option(None, help="ISO valid_from timestamp"),
) -> None:
    """Ingest a memory into a persistent MemoryMesh database."""
    mesh = MemoryMesh(db_path=db_path)
    vf_dt: Optional[datetime] = dateutil_parser.parse(valid_from) if valid_from else None
    res = mesh.ingest(
        content,
        source_id=source_id,
        source_type=source_type,
        context=_parse_context(context),
        valid_from=vf_dt,
    )
    console.print_json(res.model_dump_json())
    mesh.close()


@app.command()
def query(
    text: str = typer.Argument(..., help="Query text"),
    db_path: str = typer.Option("memorymesh.db", help="SQLite DB path"),
    context: list[str] = typer.Option([], "--context", "-c", help="Context key=value pairs"),
    as_of: Optional[str] = typer.Option(None, help="Point-in-time ISO timestamp"),
    include_historical: bool = typer.Option(False, help="Include historical memories"),
) -> None:
    """Query a persistent MemoryMesh database with context and temporal filters."""
    mesh = MemoryMesh(db_path=db_path)
    as_of_dt: Optional[datetime] = dateutil_parser.parse(as_of) if as_of else None
    resp = mesh.query(
        text,
        context=_parse_context(context),
        as_of=as_of_dt,
        include_historical=include_historical,
    )
    console.print_json(resp.model_dump_json())
    mesh.close()


if __name__ == "__main__":
    app()
