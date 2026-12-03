"""Context-aware and temporal retrieval engine for MemoryMesh."""

from __future__ import annotations

import re
from datetime import datetime, timezone

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from memorymesh.extractor import extract_inline_context
from memorymesh.graph import MemoryGraph
from memorymesh.models import (
    MemoryNode,
    MemoryStatus,
    RetrievalQuery,
    RetrievalResponse,
    RetrievedMemory,
    _ensure_utc,
)
from memorymesh.storage import MemoryStore
from memorymesh.temporal import extract_query_as_of, filter_memories_at


_ENTITY_PREFIX_RE = re.compile(
    r"\b(server|node|app|service|cluster|instance|host|worker|tenant|project|team|user|api|db|database)\s+([a-z0-9_-]{1,12})\b",
    re.I,
)
_CAMEL_CASE_RE = re.compile(r"\b([A-Z][a-z0-9]+(?:[A-Z][A-Za-z0-9]+)+)\b")
_STOP_ENTITIES = {
    "what", "which", "when", "where", "who", "whom", "whose", "why", "how",
    "does", "do", "did", "is", "are", "was", "were", "can", "could", "would", "should",
    "use", "uses", "used", "run", "runs", "have", "has", "had", "need", "needs", "work", "works",
    "tell", "show", "find", "get", "give", "check", "config", "configuration", "settings",
    "status", "info", "information", "details", "version", "rate", "limit", "currently",
    "now", "today", "present", "memory", "memories", "memorymesh", "about", "using",
}


_QUERY_STOP_WORDS = _STOP_ENTITIES | {
    "of", "in", "on", "for", "to", "a", "an", "the", "we", "our", "us", "you", "your",
    "running", "currently", "right", "now", "at", "moment",
}

_TECH_QUERY_ALIASES = {
    "python": ("python", "python3", "py", "cpython"),
    "postgresql": ("postgresql", "postgres", "pg"),
    "node.js": ("node.js", "nodejs", "node"),
    "go": ("go", "golang"),
    "kubernetes": ("kubernetes", "k8s"),
    "next.js": ("next.js", "nextjs"),
}


def _tokenize(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9_.:-]+", text.lower()) if len(t) > 1}


def _content_tokens(text: str) -> set[str]:
    toks = _tokenize(text)
    filtered = {t for t in toks if t not in _QUERY_STOP_WORDS}
    return filtered or toks


def _parse_version_tuple(val: str) -> tuple[int, ...] | None:
    m = re.match(r"^(\d+(?:\.\d+)*)$", val.strip())
    if not m:
        return None
    return tuple(int(p) for p in m.group(1).split("."))


def _detect_unknown_entities(query_text: str, memories: list[MemoryNode]) -> list[str]:
    """Identify named entities (e.g. 'Server B', 'PaymentGateway') referenced in the query that have no stored memory."""
    corpus_blobs = [
        f"{m.content} {m.claim.subject} {' '.join(m.claim.entities)}".lower()
        for m in memories
    ]
    full_corpus = " \n ".join(corpus_blobs)
    unknown: list[str] = []

    for match in _ENTITY_PREFIX_RE.finditer(query_text):
        phrase = f"{match.group(1)} {match.group(2)}"
        phrase_low = phrase.lower()
        # Ignore generic phrases like "server config" or "database backup" unless they are actually missing
        if match.group(2).lower() in _STOP_ENTITIES:
            continue
        if not re.search(rf"\b{re.escape(phrase_low)}\b", full_corpus):
            if phrase not in unknown:
                unknown.append(phrase.title() if len(match.group(2)) > 1 else f"{match.group(1).title()} {match.group(2).upper()}")

    for match in _CAMEL_CASE_RE.finditer(query_text):
        name = match.group(1)
        if name.lower() in _STOP_ENTITIES:
            continue
        if name.lower() not in full_corpus and name not in unknown:
            unknown.append(name)

    return unknown


_KNOWN_SUBJECT_CASING = {
    "authservice": "AuthService",
    "billingservice": "BillingService",
    "cacheservice": "CacheService",
    "primary db": "Primary DB",
}

_KNOWN_TECH_CASING = {
    "python": "Python",
    "postgresql": "PostgreSQL",
    "node.js": "Node.js",
    "redis": "Redis",
    "mongodb": "MongoDB",
    "mysql": "MySQL",
    "fastapi": "FastAPI",
    "django": "Django",
    "pytorch": "PyTorch",
    "tensorflow": "TensorFlow",
    "kubernetes": "Kubernetes",
    "docker": "Docker",
}


def _pretty_subject(subj: str) -> str:
    low = subj.strip().lower()
    if low in _KNOWN_SUBJECT_CASING:
        return _KNOWN_SUBJECT_CASING[low]
    acronyms = {"db", "ui", "qa", "hr", "io", "id", "ci", "cd", "os"}
    words = []
    for w in low.split():
        if (len(w) == 1 and w.isalpha()) or w in acronyms:
            words.append(w.upper())
        else:
            words.append(w.capitalize())
    return " ".join(words)


def _format_claim_sentence(mem: MemoryNode, include_context: bool = True) -> str:
    """Format any MemoryNode into a clean, uniform declarative sentence."""
    c = mem.claim
    subj = _pretty_subject(c.subject)
    val = c.value
    attr = c.attribute

    ctx_suffix = ""
    if include_context and mem.context:
        ctx_parts = []
        for k, v in mem.context.items():
            if k == "environment":
                ctx_parts.append(f"in {v}")
            elif k == "tier":
                ctx_parts.append(f"for {v}")
            elif k == "region":
                ctx_parts.append(f"in {v}")
            else:
                ctx_parts.append(f"in {k}: {v}")
        if ctx_parts:
            ctx_suffix = " " + " ".join(ctx_parts)

    qual_suffix = ""
    if c.qualifiers:
        q_parts = []
        for qk, qv in c.qualifiers.items():
            if qk == "resolved_from" and qv == "latest":
                q_parts.append("(latest via TechRegistry)")
            elif qk == "time":
                q_parts.append(f"at {qv.upper() if 'utc' in qv else qv}")
            elif qk == "retention" or qk.startswith("detail"):
                q_parts.append(f"with {qv}")
            else:
                q_parts.append(qv)
        qual_suffix = " " + " ".join(q_parts)

    use_verb = "use" if subj.lower() == "we" else "uses"
    if attr.startswith("runtime:"):
        tech_key = attr.split(":", 1)[1]
        tech = _KNOWN_TECH_CASING.get(tech_key, tech_key.capitalize())
        if val == tech_key:
            return f"{subj} {use_verb} {tech}{qual_suffix}{ctx_suffix}."
        return f"{subj} {use_verb} {tech} {val}{qual_suffix}{ctx_suffix}."

    if attr == "depends_on":
        return f"{subj} depends on {val}{ctx_suffix}."

    if attr == "schedule":
        return f"{subj} runs {val}{qual_suffix}{ctx_suffix}."

    if attr == "location":
        return f"{subj} is hosted in {val}{ctx_suffix}."

    if attr == "uses":
        return f"{subj} {use_verb} {val}{qual_suffix}{ctx_suffix}."

    if attr == "state":
        state_val = val if c.polarity else f"not {val}"
        return f"{subj} is {state_val}{ctx_suffix}."

    if attr in {
        "rate_limit", "timeout", "ttl", "port", "version", "budget",
        "retention", "limit", "replicas", "size", "tier", "plan",
        "job_title", "role", "title", "lead", "owner",
    }:
        attr_label = "TTL" if attr == "ttl" else attr.replace("_", " ")
        pretty_val = val.title() if attr in {"job_title", "role", "title", "lead", "owner"} else val
        return f"{subj} {attr_label} is {pretty_val}{qual_suffix}{ctx_suffix}."

    # Clean fallback
    raw = mem.content.strip().rstrip(".")
    raw = re.sub(
        r"^(?:creating\s+(?:a|an|the)?\s+|adding\s+(?:a|an|the)?\s+|new\s+)",
        "",
        raw,
        flags=re.I,
    ).strip()
    if raw:
        raw = raw[0].upper() + raw[1:]
    return f"{raw}."


class ContextAwareRetriever:
    """Retrieves memories ranked by semantic relevance, context compatibility, confidence, and time."""

    def __init__(self, store: MemoryStore, graph: MemoryGraph) -> None:
        self.store = store
        self.graph = graph

    def retrieve(self, query: RetrievalQuery) -> RetrievalResponse:
        cleaned_query, nl_ctx = extract_inline_context(query.query)
        target_ctx = {**nl_ctx, **{k.lower(): v.lower() for k, v in query.context.items()}}
        inferred_as_of = query.as_of or extract_query_as_of(query.query)
        as_of = _ensure_utc(inferred_as_of) if inferred_as_of else datetime.now(timezone.utc)

        q_raw_low = (cleaned_query or query.query).lower()
        is_when_query = bool(re.search(r"^\s*when\s+(?:did|was|were|will)\b", q_raw_low))
        is_history_query = bool(
            re.search(
                r"\b(?:complete|full|entire)?\s*history\b|\ball\s+(?:past|previous|versions)\b|\btimeline\b",
                q_raw_low,
            )
        )
        is_future_query = bool(
            re.search(
                r"\b(?:will|scheduled|planned|upcoming|next\s+(?:week|month|year)|tomorrow|future)\b",
                q_raw_low,
            )
        )
        effective_include_historical = query.include_historical or is_when_query or is_history_query
        effective_include_scheduled = query.include_scheduled or is_when_query or is_history_query or is_future_query

        all_memories = self.store.list_memories(subject=query.subject_filter)
        candidates = filter_memories_at(
            all_memories,
            as_of=inferred_as_of,
            include_historical=effective_include_historical,
            include_disputed=query.include_disputed,
            include_rejected=query.include_rejected,
            include_scheduled=effective_include_scheduled,
        )
        candidates = [m for m in candidates if m.confidence >= query.min_confidence]

        # Enforce context isolation: exclude memories whose context explicitly contradicts target_context
        compatible: list[tuple[MemoryNode, float, str]] = []
        for mem in candidates:
            score, note, is_mismatch = self._score_context(mem.context, target_ctx)
            if is_mismatch:
                continue
            compatible.append((mem, score, note))

        if not compatible:
            return RetrievalResponse(
                query=query.query,
                answer="I don't have any matching memories for that question and context yet.",
                as_of=as_of,
                target_context=target_ctx,
                results=[],
                warnings=["No compatible memories found for the requested context and temporal window."],
            )

        search_text = cleaned_query or query.query
        unknown_entities = _detect_unknown_entities(search_text, [m for m, _, _ in compatible])
        if unknown_entities:
            ent_list = ", ".join(f"'{e}'" for e in unknown_entities)
            return RetrievalResponse(
                query=query.query,
                answer=f"I don't have any memory about {ent_list} yet. You can teach me below!",
                as_of=as_of,
                target_context=target_ctx,
                results=[],
                unknown_entities=unknown_entities,
                warnings=[f"No stored memories mention {ent_list}. Add it via Share New Information or the quick-teach box."],
            )

        # If the query explicitly names known subject(s) (e.g. 'Server B', 'AuthService'), scope to matching memories
        q_low = search_text.lower()
        known_subjects = {m.claim.subject for m, _, _ in compatible if len(m.claim.subject) >= 2}
        explicit_subjects = {
            subj
            for subj in known_subjects
            if re.search(rf"\b{re.escape(subj)}\b", q_low)
        }
        if explicit_subjects:
            scoped = [
                (m, cs, cn)
                for (m, cs, cn) in compatible
                if m.claim.subject in explicit_subjects
                or any(re.search(rf"\b{re.escape(s)}\b", m.content.lower()) for s in explicit_subjects)
            ]
            if scoped:
                compatible = scoped

        # Compute TF-IDF + lexical/entity overlap relevance
        docs = [
            f"{m.content} {m.claim.subject} {m.claim.attribute} {m.claim.value} {' '.join(m.tags)}"
            for m, _, _ in compatible
        ]
        tfidf_scores = self._compute_tfidf(search_text, docs)
        q_tokens = _content_tokens(search_text)

        scored: list[RetrievedMemory] = []
        warnings: list[str] = []

        for idx, (mem, ctx_score, ctx_note) in enumerate(compatible):
            doc_tokens = _tokenize(docs[idx])
            lexical_overlap = len(q_tokens & doc_tokens) / max(1, len(q_tokens))
            subject_hit = 0.35 if mem.claim.subject in explicit_subjects else (0.20 if re.search(rf"\b{re.escape(mem.claim.subject)}\b", q_low) else 0.0)
            tech_hit = 0.0
            if mem.claim.attribute.startswith("runtime:"):
                tech_name = mem.claim.attribute.split(":", 1)[1]
                aliases = _TECH_QUERY_ALIASES.get(tech_name, (tech_name,))
                if any(re.search(rf"\b{re.escape(al)}\b", q_low) for al in aliases):
                    tech_hit = 0.35
            relevance = min(1.0, float(0.55 * tfidf_scores[idx] + 0.30 * lexical_overlap + subject_hit + tech_hit))
            if relevance < 0.16:
                continue

            status_boost = (
                0.05
                if (inferred_as_of is None and mem.status == MemoryStatus.CURRENT)
                else 0.0
            )
            combined = round(
                0.55 * relevance + 0.25 * ctx_score + 0.20 * mem.confidence + status_boost,
                4,
            )

            active_conflicts = self.graph.get_active_conflicts_for(mem.id)
            dependencies = self.graph.get_dependencies_of(mem.id)
            impacted = self.graph.get_impacted_by(mem.id)

            scored.append(
                RetrievedMemory(
                    memory=mem,
                    relevance_score=round(relevance, 4),
                    context_match_score=round(ctx_score, 4),
                    combined_score=combined,
                    context_notes=ctx_note,
                    active_conflicts=active_conflicts,
                    dependencies=dependencies,
                    dependents_impacted=impacted,
                )
            )

        scored.sort(key=lambda r: r.combined_score, reverse=True)

        # Superlative version query reasoning ("which is the most recent <tech> version?")
        is_latest_query = bool(re.search(r"\b(?:most\s+recent|latest|newest|highest)\b", q_low))
        if is_latest_query:
            all_runtime_techs = {
                r.memory.claim.attribute.split(":", 1)[1]
                for r in scored
                if r.memory.claim.attribute.startswith("runtime:")
            }
            mentioned_techs = {
                tech_key
                for tech_key in (set(_KNOWN_TECH_CASING.keys()) | all_runtime_techs)
                if tech_key in q_low
            }
            runtime_matches = [
                r for r in scored
                if r.memory.claim.attribute.startswith("runtime:")
                and _parse_version_tuple(r.memory.claim.value) is not None
                and (not mentioned_techs or r.memory.claim.attribute.split(":", 1)[1] in mentioned_techs)
            ]
            if runtime_matches:
                runtime_matches.sort(
                    key=lambda r: (_parse_version_tuple(r.memory.claim.value) or (0,), r.combined_score),
                    reverse=True,
                )
                scored = runtime_matches + [r for r in scored if r not in runtime_matches]

        if is_history_query or is_when_query:
            # Narrow to mentioned runtime/attribute if specified (e.g. "Python version history")
            all_runtime_techs = {
                r.memory.claim.attribute.split(":", 1)[1]
                for r in scored
                if r.memory.claim.attribute.startswith("runtime:")
            }
            mentioned_techs = {
                tech_key
                for tech_key in (set(_KNOWN_TECH_CASING.keys()) | all_runtime_techs)
                if tech_key in q_low
            }
            if mentioned_techs:
                attr_filtered = [
                    r for r in scored
                    if r.memory.claim.attribute.startswith("runtime:")
                    and r.memory.claim.attribute.split(":", 1)[1] in mentioned_techs
                ]
                if attr_filtered:
                    scored = attr_filtered

            if is_history_query:
                # Chronological order (oldest -> newest) for complete history
                scored.sort(key=lambda r: _ensure_utc(r.memory.temporal.valid_from))
            elif is_when_query:
                # If query asks "from <old_value>" (e.g. "from Python 3.10"), locate superseded old memory first
                from_val_match = re.search(r"\bfrom\s+(?:[a-z.]+\s+)?([a-z0-9._-]+)\b", q_low)
                if from_val_match:
                    target_val = from_val_match.group(1)
                    exact_old = [r for r in scored if r.memory.claim.value.lower() == target_val]
                    if exact_old:
                        scored = exact_old + [r for r in scored if r not in exact_old]

        limit = max(query.top_k, len(scored)) if is_history_query else query.top_k
        top_results = scored[:limit]

        if not top_results:
            return RetrievalResponse(
                query=query.query,
                answer="I don't have anything saved about that yet — share the details here and I'll remember it.",
                as_of=as_of,
                target_context=target_ctx,
                results=[],
                warnings=["No matching updates found for this question."],
            )

        for item in top_results:
            if item.memory.status == MemoryStatus.DISPUTED:
                warnings.append(
                    f"DISPUTED: \"{item.memory.content}\" currently has {len(item.active_conflicts)} conflicting report(s)."
                )
            elif item.memory.status == MemoryStatus.PENDING_VERIFICATION:
                warnings.append(
                    f"Awaiting verification: \"{item.memory.content}\" needs review due to a contradiction."
                )
            if item.memory.needs_review:
                note_txt = "; ".join(item.memory.impact_notes)
                warnings.append(
                    f"Needs review: \"{item.memory.content}\"" + (f" ({note_txt})" if note_txt else "")
                )

        answer = self._format_answer(
            top_results,
            target_ctx,
            inferred_as_of,
            is_latest_query=is_latest_query,
            is_when_query=is_when_query,
            is_history_query=is_history_query,
            store=self.store,
        )

        top_mem = top_results[0].memory
        since_date = top_mem.temporal.valid_from.date().isoformat()
        related_all = [
            m
            for m in all_memories
            if m.claim.subject == top_mem.claim.subject and m.claim.attribute == top_mem.claim.attribute
        ]
        previous_facts = [
            {
                "id": m.id,
                "value": m.claim.value,
                "content": m.content,
                "valid_from": m.temporal.valid_from.date().isoformat(),
                "valid_to": m.temporal.valid_to.date().isoformat() if m.temporal.valid_to else None,
            }
            for m in sorted(related_all, key=lambda x: _ensure_utc(x.temporal.valid_from), reverse=True)
            if m.status == MemoryStatus.HISTORICAL and m.id != top_mem.id
        ]
        rejected_claims = [
            {
                "id": m.id,
                "content": m.content,
                "reason": m.rejected_reason or m.status_reason or "Rejected by gatekeeper.",
                "valid_from": m.temporal.valid_from.date().isoformat(),
            }
            for m in sorted(related_all, key=lambda x: _ensure_utc(x.created_at), reverse=True)
            if m.status == MemoryStatus.REJECTED
        ]

        return RetrievalResponse(
            query=query.query,
            answer=answer,
            since_date=since_date,
            previous_facts=previous_facts,
            rejected_claims=rejected_claims,
            as_of=as_of,
            target_context=target_ctx,
            results=top_results,
            warnings=warnings,
        )

    @staticmethod
    def _format_answer(
        top_results: list[RetrievedMemory],
        target_ctx: dict[str, str],
        inferred_as_of: object,
        is_latest_query: bool = False,
        is_when_query: bool = False,
        is_history_query: bool = False,
        store: MemoryStore | None = None,
    ) -> str:
        if not top_results:
            return "No matching memory found."
        if is_history_query:
            subj = _pretty_subject(top_results[0].memory.claim.subject)
            entries = []
            for r in top_results:
                m = r.memory
                st_tag = "Current" if m.status == MemoryStatus.CURRENT else m.status.value.replace("_", " ").title()
                vf = m.temporal.valid_from.strftime("%b %d, %Y")
                vt = m.temporal.valid_to.strftime("%b %d, %Y") if m.temporal.valid_to else "Present"
                entries.append(f"[{st_tag}] {m.claim.value} ({vf} -> {vt})")
            return f"History for {subj}: " + " ; ".join(entries)

        if is_when_query:
            m = top_results[0].memory
            subj = _pretty_subject(m.claim.subject)
            if m.status == MemoryStatus.SCHEDULED:
                dt_str = m.temporal.valid_from.strftime("%b %d, %Y")
                return f"{subj} is scheduled to change to {m.claim.value} on {dt_str}."
            if m.superseded_by and store is not None:
                nxt = store.get_memory(m.superseded_by)
                if nxt is not None:
                    dt_str = nxt.temporal.valid_from.strftime("%b %d, %Y")
                    rec_str = nxt.recorded_at.strftime("%b %d, %Y")
                    return f"{subj} changed from {m.claim.value} to {nxt.claim.value} on {dt_str} (recorded {rec_str})."
            if m.temporal.valid_to is not None:
                dt_str = m.temporal.valid_to.strftime("%b %d, %Y")
                return f"{subj} stopped using {m.claim.value} on {dt_str}."
            dt_str = m.temporal.valid_from.strftime("%b %d, %Y")
            rec_str = m.recorded_at.strftime("%b %d, %Y")
            return f"{subj} started {m.claim.value} on {dt_str} (recorded {rec_str})."

        top = top_results[0].memory
        parts: list[str] = []
        if inferred_as_of is not None:
            tag = (
                " (historical)"
                if top.status == MemoryStatus.HISTORICAL
                else (" (scheduled)" if top.status == MemoryStatus.SCHEDULED else "")
            )
            parts.append(f"As of {inferred_as_of.strftime('%b %Y')}{tag}:")
        elif top.status == MemoryStatus.SCHEDULED:
            parts.append(f"Scheduled (effective {top.temporal.valid_from.strftime('%b %d, %Y')}):")
        sentence = _format_claim_sentence(top, include_context=not bool(target_ctx))
        if is_latest_query and top.claim.attribute.startswith("runtime:"):
            tech_key = top.claim.attribute.split(":", 1)[1]
            tech = _KNOWN_TECH_CASING.get(tech_key, tech_key.capitalize())
            parts.append(f"We're currently using {tech} {top.claim.value} — {sentence}")
        else:
            parts.append(sentence)
        if top.status == MemoryStatus.DISPUTED:
            peers = [
                _format_claim_sentence(r.memory, include_context=False)
                for r in top_results[1:]
                if r.memory.status == MemoryStatus.DISPUTED
            ]
            if peers:
                parts.append(f"(Heads up — another report says: '{peers[0]}')")
            else:
                parts.append("(Heads up — this currently has conflicting reports awaiting review.)")
        return " ".join(parts)

    @staticmethod
    def _compute_tfidf(query: str, docs: list[str]) -> np.ndarray:
        if not docs:
            return np.zeros(0)
        try:
            vec = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
            matrix = vec.fit_transform([query, *docs])
            sims = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
            return sims
        except ValueError:
            return np.zeros(len(docs))

    @staticmethod
    def _score_context(mem_ctx: dict[str, str], target_ctx: dict[str, str]) -> tuple[float, str, bool]:
        """Return (score, explanation, is_hard_mismatch)."""
        if not target_ctx:
            if not mem_ctx:
                return 1.0, "Global memory (no context restriction)", False
            return 0.75, f"Scoped memory ({mem_ctx}) returned for unscoped query", False

        if not mem_ctx:
            return 0.70, "Global default applies to target context", False

        shared = set(mem_ctx.keys()) & set(target_ctx.keys())
        for k in shared:
            if mem_ctx[k] != target_ctx[k]:
                return 0.0, f"Context mismatch on '{k}': {mem_ctx[k]} != {target_ctx[k]}", True

        matched = sum(1 for k, v in target_ctx.items() if mem_ctx.get(k) == v)
        ratio = matched / len(target_ctx)
        if matched == len(target_ctx) and len(mem_ctx) == len(target_ctx):
            return 1.0, f"Exact context match ({mem_ctx})", False
        return round(0.75 + 0.25 * ratio, 4), f"Partial context match ({mem_ctx})", False
