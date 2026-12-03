# MemoryMesh: Conflict-Aware Long-Term AI Memory

MemoryMesh is a conflict-aware long-term memory engine for AI agents. Instead of blindly appending statements into a vector store, it evaluates every incoming memory against existing knowledge and decides whether to **`ADD`**, **`REPLACE`**, **`MODIFY`**, **`COEXIST`**, or **`REJECT`** it—while maintaining temporal validity, source provenance, confidence scoring, context scopes, and dependency impact propagation.

## Architecture

- **Structured Claim Extractor** (`memorymesh/extractor.py`): Parses natural language statements into normalized `(subject, attribute, value, polarity, qualifiers)`, transition cues (`migrated to`, `upgraded from X to Y`), inline context (`in staging`, `in production`), and dependency references.
- **Temporal Reasoning System** (`memorymesh/temporal.py`): Tracks `valid_from` / `valid_to` intervals, parses explicit/relative temporal cues, rejects stale out-of-order overrides, and supports point-in-time (`as_of`) queries and entity timelines.
- **Contradiction & Decision Engine** (`memorymesh/contradiction.py`):
  - **`REPLACE`**: Supersedes outdated truths (e.g. `"Server A uses Python 3.10"` -> `"Server A migrated to Python 3.12"`), marks the prior claim `HISTORICAL`, closes its `valid_to`, adds a `SUPERSEDES` edge, and cascades impact warnings to dependent memories.
  - **`MODIFY`**: Refines existing claims with additional qualifiers/precision or corroborates them across independent sources, boosting confidence and preserving revision lineage (`MODIFIES` edge).
  - **`COEXIST`**: Keeps context-scoped facts simultaneously active when contexts are disjoint (e.g. `environment=staging` vs `environment=production`), or marks genuinely ambiguous equal-authority conflicts as `DISPUTED` with active warnings.
  - **`REJECT`**: Blocks low-reliability rumors or temporally stale claims from corrupting verified truth, logging a `REJECTED_BY` edge and full audit record.
- **Memory Graph** (`memorymesh/graph.py`): NetworkX-backed directed multi-graph storing typed edges (`SUPERSEDES`, `MODIFIES`, `COEXISTS_WITH`, `CONTRADICTS`, `REJECTED_BY`, `DEPENDS_ON`, `IMPACTS`, `ABOUT`).
- **Provenance & Confidence Engine** (`memorymesh/confidence.py`): Computes explainable confidence from source authority tiers, multi-source corroboration, recency decay, and active contradiction penalties.
- **Context-Aware Retrieval** (`memorymesh/retrieval.py`): Ranks memories using TF-IDF + lexical/entity overlap, strict context compatibility, temporal validity windows, and confidence—surfacing active disputes and dependency impact alerts.

## Quickstart

### Run the Conflict Demonstration (CLI)
```bash
python -m memorymesh.cli demo
```

### Launch the Interactive Web Dashboard & API
```bash
python -m memorymesh.cli serve
# Open http://127.0.0.1:8000
```

### Python API Example
```python
from datetime import datetime, timezone
from memorymesh import MemoryMesh, SourceType

mesh = MemoryMesh()

mesh.ingest(
    "Server A uses Python 3.10.",
    source_id="ci:deploy-1",
    source_type=SourceType.CI_CD_PIPELINE,
    valid_from=datetime(2025, 1, 15, tzinfo=timezone.utc),
)
mesh.ingest(
    "Server A migrated to Python 3.12.",
    source_id="ci:deploy-2",
    source_type=SourceType.CI_CD_PIPELINE,
    valid_from=datetime(2026, 6, 1, tzinfo=timezone.utc),
)

# Current truth -> Python 3.12
now_resp = mesh.query("What Python version does Server A use?")
# Point-in-time 2025 -> Python 3.10
past_resp = mesh.query(
    "What Python version does Server A use?",
    as_of=datetime(2025, 3, 1, tzinfo=timezone.utc),
)
```

### Run Tests
```bash
pytest -v
```
