"""Structured claim, context, and dependency extractor for MemoryMesh."""

from __future__ import annotations

import re
from typing import Optional

from memorymesh.models import SourceType, StructuredClaim
from memorymesh.temporal import has_transition_cue


_KNOWN_TECHS = (
    "python",
    "node.js",
    "nodejs",
    "node",
    "postgresql",
    "postgre sql",
    "postgres",
    "mysql",
    "redis",
    "mongodb",
    "java",
    "go",
    "golang",
    "rust",
    "ruby",
    "php",
    "kubernetes",
    "k8s",
    "docker",
    "terraform",
    "pytorch",
    "tensorflow",
    "fastapi",
    "django",
    "react",
    "next.js",
    "nextjs",
    "vue",
    "angular",
    "typescript",
    "kafka",
    "elasticsearch",
    "nginx",
    "rabbitmq",
    "sqlite",
    "mariadb",
    "clickhouse",
    "spring",
    "bun",
    "deno",
    "ubuntu",
    "debian",
    "alpine",
)

_TECH_ALIASES = {
    "postgres": "postgresql",
    "postgre sql": "postgresql",
    "nodejs": "node.js",
    "node": "node.js",
    "nextjs": "next.js",
    "golang": "go",
    "k8s": "kubernetes",
}

_NON_TECH_WORDS = {
    "version", "port", "tier", "level", "step", "phase", "sprint", "chapter",
    "page", "line", "item", "part", "unit", "cluster", "region", "zone",
}

_NEGATION_WORDS = ("not ", "no longer ", "never ", "disabled", "inactive", "offline", "deprecated", "false")
_OPPOSITE_VALUES = {
    "enabled": "disabled",
    "disabled": "enabled",
    "active": "inactive",
    "inactive": "active",
    "online": "offline",
    "offline": "online",
    "healthy": "unhealthy",
    "unhealthy": "healthy",
    "true": "false",
    "false": "true",
    "allowed": "blocked",
    "blocked": "allowed",
    "public": "private",
    "private": "public",
}

_CONTEXT_PATTERNS: list[tuple[re.Pattern[str], str, Optional[str]]] = [
    (re.compile(r"\bin\s+(production|prod|staging|stage|testing|test|dev|development|qa|local)\b", re.I), "environment", None),
    (re.compile(r"\b(production|prod|staging|stage|testing|test|dev|development)\s+(?=(?:server|node|app|service|cluster|database|db|instance|worker)\b)", re.I), "environment", None),
    (re.compile(r"\bfor\s+(enterprise|free|pro|starter|team|internal|external)\s*(?:tier|plan|users)?\b", re.I), "tier", None),
    (re.compile(r"\bin\s+((?:us|eu|ap|sa|ca|me|af)-(?:east|west|north|south|central|southeast|northeast)-\d+)\b", re.I), "region", None),
    (re.compile(r"\bon\s+(linux|windows|macos|darwin|arm64|x86_64)\b", re.I), "platform", None),
]

_DEPENDENCY_PATTERN = re.compile(
    r"\b(?:depends\s+on|relies\s+on|requires|built\s+on|backed\s+by|powered\s+by|targets)\s+([^,.;]+)",
    re.I,
)

_TRAILING_TIME_PATTERN = re.compile(
    r"\s+\b(?:in|since|as of|from|until|before|during|starting|effective|on|by|after|for)\s+(?:"
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"(?:\s+\d{1,2}(?:st|nd|rd|th)?,?)?(?:\s+20\d{2})?"
    r"|20\d{2}|\d{4}-\d{2}-\d{2}(?:[T\s]\d{2}:\d{2}(?::\d{2})?Z?)?)"
    r"(?:\s+(?:until|to|before)\s+[^.]+)?\.?$"
    r"|\s+\b(?:tomorrow|next\s+week|next\s+month|next\s+year|yesterday|last\s+week|last\s+month)\.?$",
    re.I,
)


def extract_inline_context(text: str) -> tuple[str, dict[str, str]]:
    """Extract inline context qualifiers (e.g. 'in staging', 'for enterprise') and return cleaned text."""
    extracted: dict[str, str] = {}
    cleaned = text
    for pattern, key, fixed_val in _CONTEXT_PATTERNS:
        match = pattern.search(cleaned)
        if match:
            raw_val = (fixed_val or match.group(1)).strip().lower()
            if raw_val == "prod":
                raw_val = "production"
            elif raw_val == "stage":
                raw_val = "staging"
            elif raw_val == "dev":
                raw_val = "development"
            elif raw_val == "test":
                raw_val = "testing"
            extracted[key] = raw_val
            # Remove inline context phrase from main clause so core value stays clean
            cleaned = (cleaned[: match.start()] + " " + cleaned[match.end() :]).strip()

    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    return cleaned, extracted


def split_compound_claims(text: str) -> list[str]:
    """Split multi-context statements like 'Server A uses Python 3.12 in production, but Python 3.10 in testing.'"""
    m = re.match(
        r"^(?P<subj>.+?)\s+(?P<verb>uses|runs|has|is)\s+(?P<first>.+?),\s*(?:but|while|whereas)\s+(?P<second>.+)$",
        text.strip(),
        flags=re.I,
    )
    if not m:
        return [text]
    subj = m.group("subj").strip()
    verb = m.group("verb").strip()
    first = m.group("first").strip().rstrip(".")
    second = m.group("second").strip().rstrip(".")
    # If second already repeats a subject+verb, keep as-is; otherwise prepend subject+verb
    if re.match(rf"^{re.escape(subj)}\b", second, flags=re.I):
        return [f"{subj} {verb} {first}.", f"{second}."]
    return [f"{subj} {verb} {first}.", f"{subj} {verb} {second}."]


def extract_dependencies(text: str) -> list[str]:
    """Extract referenced dependency targets from natural language."""
    targets: list[str] = []
    for match in _DEPENDENCY_PATTERN.finditer(text):
        phrase = match.group(1).strip(" .")
        # Trim trailing runtime qualifier like "Server A running Python 3.10" -> keep both "server a" and full phrase
        sub_split = re.split(r"\s+(?:running|using|with|on)\s+", phrase, maxsplit=1, flags=re.I)
        for part in sub_split:
            norm = _norm(part)
            if norm and norm not in targets:
                targets.append(norm)
    return targets


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower()).strip(" .\"'")


def _normalize_tech(name: str) -> str:
    low = name.strip().lower()
    return _TECH_ALIASES.get(low, low)


def extract_claim(raw_text: str) -> StructuredClaim:
    """Parse raw memory text into a normalized StructuredClaim."""
    text = raw_text.strip()
    is_transition = has_transition_cue(text)
    dependency_targets = extract_dependencies(text)

    # Strip trailing/inline context phrases for cleaner subject/attribute/value parsing
    clause, _ = extract_inline_context(text)

    # Strip leading month/correction labels, temporal clauses, and trailing time phrases
    clause = re.sub(
        r"^(?:(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s*:\s*|"
        r"(?:correction|clarification|update)\s*:\s*|"
        r"(?:user\s+clarifies\s+that|actually|note\s+that)\s*,?\s*|"
        r"in\s+20\d{2}|as\s+of\s+[^,]+|since\s+[^,]+|currently|previously|formerly|originally|historically)\s*,?\s*",
        "",
        clause,
        flags=re.I,
    ).strip()
    clause = _TRAILING_TIME_PATTERN.sub("", clause).strip(" .")
    clause = re.sub(r"\b(?:actually|currently|originally|previously|formerly|right\s+now|at\s+the\s+moment)\s+", "", clause, flags=re.I).strip()
    clause = re.sub(r"\s+(?:in|while)\s+running\b", "", clause, flags=re.I).strip(" .")

    # Strip conversational preambles & attribution prefixes ("CTO says ...", "Official deployment log shows ...")
    clause = re.sub(
        r"^(?:creating\s+(?:a|an|the)?\s+|create\s+(?:a|an|the)?\s+|adding\s+(?:a|an|the)?\s+|add\s+(?:a|an|the)?\s+|we\s+have\s+(?:a|an)?\s+|there\s+is\s+(?:a|an)?\s+|new\s+)",
        "",
        clause,
        flags=re.I,
    ).strip()
    clause = re.sub(
        r"^(?:the\s+)?(?:(?:official|verified)\s+)?(?:deployment|deploy|ops|server|production|ci/?cd|pipeline|monitoring|telemetry)\s+(?:log|output|logs?)\s*(?:shows?|reports?|says?|confirms?|states?|indicating|:)\s*(?:that\s+)?",
        "",
        clause,
        flags=re.I,
    ).strip()
    clause = re.sub(
        r"^(?:the\s+)?(?:cto|ceo|coo|founder|executive|manager|engineering\s+manager|project\s+manager|team\s+lead|developer|dev|devops|qa|analyst|intern)\s+(?:says?|states?|reports?|claims?|thinks?|mentioned)\s*(?:that\s+)?",
        "",
        clause,
        flags=re.I,
    ).strip()
    clause = re.sub(r"\b(?:which|that)\s+(?=(?:uses|runs|has|is|supports|depends|requires)\b)", "", clause, flags=re.I).strip()

    # 0. Possessive attribute change or state: "User's job title changed from Developer to Senior Developer" / "User's job title is Developer"
    poss_change = re.match(
        r"^(?P<subj>.+?)'s\s+(?P<attr>[a-z][a-z\s_-]{1,30}?)\s+(?:changed|updated|promoted|switched)\s+from\s+(?P<old>.+?)\s+to\s+(?P<new>.+)$",
        clause,
        flags=re.I,
    )
    if poss_change:
        subj = _norm(poss_change.group("subj"))
        attr = _norm(poss_change.group("attr")).replace(" ", "_")
        old_val = _norm(poss_change.group("old"))
        new_val = _norm(poss_change.group("new"))
        return StructuredClaim(
            subject=subj,
            attribute=attr,
            value=new_val,
            polarity=True,
            is_transition=True,
            previous_value=old_val,
            dependency_targets=dependency_targets,
            entities=_collect_entities(subj, new_val, dependency_targets),
        )

    poss_is = re.match(
        r"^(?P<subj>.+?)'s\s+(?P<attr>[a-z][a-z\s_-]{1,30}?)\s+(?:is|was|became)\s+(?:now\s+)?(?P<val>.+)$",
        clause,
        flags=re.I,
    )
    if poss_is:
        subj = _norm(poss_is.group("subj"))
        attr = _norm(poss_is.group("attr")).replace(" ", "_")
        polarity, clean_val, quals = _split_polarity_and_qualifiers(poss_is.group("val"))
        return StructuredClaim(
            subject=subj,
            attribute=attr,
            value=clean_val,
            polarity=polarity,
            qualifiers=quals,
            is_transition=is_transition,
            dependency_targets=dependency_targets,
            entities=_collect_entities(subj, clean_val, dependency_targets),
        )

    # 1. Explicit "from X to Y" transition
    from_to = re.match(
        r"^(?P<subj>.+?)\s+(?:was\s+)?(?:migrated|upgraded|switched|moved|transitioned|updated|changed)\s+from\s+(?P<old>.+?)\s+to\s+(?P<new>.+)$",
        clause,
        flags=re.I,
    )
    if from_to:
        subj = _norm(from_to.group("subj"))
        old_raw = from_to.group("old").strip()
        new_raw = from_to.group("new").strip()
        attr, val, quals = _interpret_value("uses", new_raw)
        _, old_val, _ = _interpret_value("uses", old_raw)
        return StructuredClaim(
            subject=subj,
            attribute=attr,
            value=val,
            polarity=True,
            qualifiers=quals,
            is_transition=True,
            previous_value=old_val,
            dependency_targets=dependency_targets,
            entities=_collect_entities(subj, val, dependency_targets),
        )

    # 2. Role assignment: "Alice is [now] [the] <role> of <org>"
    role_match = re.match(
        r"^(?P<person>.+?)\s+(?:is|became|was)\s+(?:now\s+)?(?:the\s+)?(?P<role>[a-z][a-z\s_-]{1,30}?)\s+(?:of|for)\s+(?P<org>.+)$",
        clause,
        flags=re.I,
    )
    if role_match:
        person = _norm(role_match.group("person"))
        role = _norm(role_match.group("role")).replace(" ", "_")
        org = _norm(role_match.group("org"))
        return StructuredClaim(
            subject=org,
            attribute=role,
            value=person,
            polarity=True,
            is_transition=is_transition,
            dependency_targets=dependency_targets,
            entities=_collect_entities(org, person, dependency_targets),
        )

    # 3. Dependency statement: "<Subject> depends on / requires <Target>"
    dep_match = re.match(
        r"^(?P<subj>.+?)\s+(?:depends\s+on|relies\s+on|requires)\s+(?P<target>.+)$",
        clause,
        flags=re.I,
    )
    if dep_match:
        subj = _norm(dep_match.group("subj"))
        target = _norm(dep_match.group("target"))
        return StructuredClaim(
            subject=subj,
            attribute="depends_on",
            value=target,
            polarity=True,
            is_transition=is_transition,
            dependency_targets=dependency_targets or [target],
            entities=_collect_entities(subj, target, dependency_targets),
        )

    # 4. "<Subject> <attr> is/are/was [not] <value>" (e.g. "AuthService rate limit is 100 req/min")
    attr_is_match = re.match(
        r"^(?P<subj>[A-Za-z0-9_.-]+(?:\s+[A-Za-z0-9_.-]+)?)\s+(?P<attr>rate\s+limit|timeout|ttl|port|version|status|state|owner|lead|region|host|endpoint|budget|retention|schedule|limit|replicas|size|tier|plan|python\s+version)\s+(?:will\s+be|is|are|was|were|set\s+to|=)\s+(?P<val>.+)$",
        clause,
        flags=re.I,
    )
    if attr_is_match:
        subj = _norm(attr_is_match.group("subj"))
        raw_attr = _norm(attr_is_match.group("attr")).replace(" ", "_")
        if raw_attr == "python_version":
            raw_attr = "runtime:python"
        val_raw = attr_is_match.group("val").strip()
        polarity, clean_val, quals = _split_polarity_and_qualifiers(val_raw)
        return StructuredClaim(
            subject=subj,
            attribute=raw_attr,
            value=clean_val,
            polarity=polarity,
            qualifiers=quals,
            is_transition=is_transition,
            dependency_targets=dependency_targets,
            entities=_collect_entities(subj, clean_val, dependency_targets),
        )

    # 5. General "<Subject> <verb> <Value>"
    verb_match = re.match(
        r"^(?P<subj>.+?)\s+(?P<verb>(?:does\s+not\s+use|do\s+not\s+use|will\s+not\s+use|no\s+longer\s+uses|no\s+longer\s+use|no\s+longer\s+runs|was\s+migrated\s+to|was\s+upgraded\s+to|was\s+updated\s+to|will\s+be\s+upgraded\s+to|will\s+migrate\s+to|will\s+upgrade\s+to|will\s+switch\s+to|will\s+move\s+to|will\s+update\s+to|will\s+use|will\s+run|will\s+support|will\s+have|will\s+be|scheduled\s+to\s+upgrade\s+to|scheduled\s+to\s+migrate\s+to|scheduled\s+to\s+use|plans\s+to\s+upgrade\s+to|plans\s+to\s+use|migrated\s+to|upgraded\s+to|switched\s+to|moved\s+to|transitioned\s+to|replaced\s+with|updated\s+to|changed\s+to|used\s+to\s+use|used\s+to\s+run|currently\s+uses|currently\s+use|currently\s+using|now\s+uses|now\s+use|now\s+using|now\s+runs|are\s+using|am\s+using|is\s+using|are\s+running|is\s+running|is\s+hosted\s+in|hosted\s+in|is\s+located\s+in|runs\s+on|runs|run|uses|use|used|supports|has|have|is\s+not|is|are|was|were))\s+(?P<val>.+)$",
        clause,
        flags=re.I,
    )
    if verb_match:
        subj = _norm(verb_match.group("subj"))
        verb = _norm(verb_match.group("verb"))
        val_raw = verb_match.group("val").strip()
        polarity = not ("not" in verb or "no longer" in verb)
        attr, clean_val, quals = _interpret_value(verb, val_raw)
        if not polarity and clean_val in _OPPOSITE_VALUES:
            clean_val = _OPPOSITE_VALUES[clean_val]
            polarity = True
        elif clean_val in ("disabled", "inactive", "offline", "deprecated", "false"):
            polarity = False
        return StructuredClaim(
            subject=subj,
            attribute=attr,
            value=clean_val,
            polarity=polarity,
            qualifiers=quals,
            is_transition=is_transition,
            dependency_targets=dependency_targets,
            entities=_collect_entities(subj, clean_val, dependency_targets),
        )

    # 6. Fallback atomic claim
    norm_clause = _norm(clause)
    tokens = norm_clause.split()
    subj = " ".join(tokens[:2]) if len(tokens) >= 2 else norm_clause
    return StructuredClaim(
        subject=subj,
        attribute="fact",
        value=norm_clause,
        polarity=not any(w in norm_clause for w in ("not ", "never ", "no longer ")),
        is_transition=is_transition,
        dependency_targets=dependency_targets,
        entities=_collect_entities(subj, norm_clause, dependency_targets),
    )


def _split_polarity_and_qualifiers(val_raw: str) -> tuple[bool, str, dict[str, str]]:
    """Separate negation and trailing 'at ... / with ... / for ...' qualifiers from core value."""
    polarity = True
    text = val_raw.strip(" .")
    if re.match(r"^(?:not|no longer|never)\s+", text, flags=re.I):
        polarity = False
        text = re.sub(r"^(?:not|no longer|never)\s+", "", text, flags=re.I).strip()

    qualifiers: dict[str, str] = {}
    core = text
    # Extract trailing qualifiers like "at 02:00 UTC with 30-day retention" or "with Poetry"
    qual_match = re.search(r"\s+(?=(?:at|with|using|via|including)\s+)", text, flags=re.I)
    if qual_match:
        core = text[: qual_match.start()].strip()
        tail = text[qual_match.start() :].strip()
        for idx, part in enumerate(re.split(r"\s+(?=(?:at|with|using|via|including)\s+)", tail, flags=re.I)):
            part_clean = _norm(part)
            if part_clean.startswith("at "):
                qualifiers["time"] = part_clean[3:].strip()
            elif part_clean.startswith("with "):
                val_p = part_clean[5:].strip()
                key_p = "retention" if "retention" in val_p else f"detail_{idx}"
                qualifiers[key_p] = val_p
            elif part_clean:
                qualifiers[f"qualifier_{idx}"] = part_clean

    core_norm = _norm(core)
    if core_norm in ("disabled", "inactive", "offline", "deprecated", "false"):
        polarity = False
    return polarity, core_norm, qualifiers


def _interpret_value(verb: str, val_raw: str) -> tuple[str, str, dict[str, str]]:
    """Map verb + value phrase to canonical (attribute, value, qualifiers)."""
    polarity, clean_val, quals = _split_polarity_and_qualifiers(val_raw)

    # Check if value mentions a known runtime/technology + version (e.g., "Python 3.10", "latest Python")
    for tech in _KNOWN_TECHS:
        pattern = re.compile(rf"\b({re.escape(tech)})\b(?:\s+v?([0-9]+(?:\.[0-9]+)*))?", re.I)
        m = pattern.search(clean_val)
        if m:
            norm_tech = _normalize_tech(m.group(1))
            version = m.group(2)
            attr = f"runtime:{norm_tech}"
            remainder = _norm(clean_val[: m.start()] + " " + clean_val[m.end() :])
            if version:
                val = version
            elif re.search(r"\b(?:latest|newest|current(?:\s+release)?)\b", remainder, flags=re.I):
                val = "latest"
                quals["resolved_from"] = "latest"
                remainder = re.sub(r"\b(?:the|latest|newest|current(?:\s+release)?|version\s+of|in\s+running)\b", "", remainder, flags=re.I)
                remainder = _norm(remainder)
            else:
                val = norm_tech
            # Any remaining words in clean_val outside tech+version become qualifier
            if remainder and remainder not in ("version", "v"):
                quals["detail"] = remainder
            return attr, val, quals

    # Generic "<TechName> <Version>" fallback for any software stack (e.g., "Kafka 3.8", "MyCustomTool 2.1")
    if any(k in verb for k in ("use", "run", "migrat", "upgrad", "switch", "updat", "chang", "transition", "support")):
        gen_tech = re.match(r"^([a-z][a-z0-9.+#_-]{1,24})\s+v?(\d+(?:\.\d+){0,3})$", clean_val, flags=re.I)
        if gen_tech and gen_tech.group(1).lower() not in _NON_TECH_WORDS:
            norm_tech = _normalize_tech(gen_tech.group(1))
            return f"runtime:{norm_tech}", gen_tech.group(2), quals

    # Schedule verbs ("runs daily")
    if "run" in verb and any(w in clean_val for w in ("daily", "hourly", "weekly", "monthly", "cron")):
        return "schedule", clean_val, quals

    # Location verbs ("hosted in us-east-1", "moved to eu-west-1")
    if any(k in verb for k in ("hosted", "located", "moved to")):
        return "location", clean_val, quals

    # Status / state ("is enabled", "is deprecated", "is offline")
    if clean_val in _OPPOSITE_VALUES or clean_val in ("deprecated", "active", "ready", "maintenance"):
        return "state", clean_val, quals

    # Fallback attribute derived from verb
    verb_attr_map = {
        "uses": "uses",
        "used to use": "uses",
        "now uses": "uses",
        "migrated to": "uses",
        "upgraded to": "uses",
        "switched to": "uses",
        "transitioned to": "uses",
        "updated to": "uses",
        "changed to": "uses",
        "runs on": "platform",
        "runs": "behavior",
        "supports": "supports",
        "has": "property",
        "is": "state",
        "is not": "state",
        "are": "state",
        "was": "state",
    }
    attr = verb_attr_map.get(verb, "fact")
    return attr, clean_val, quals


def _collect_entities(subject: str, value: str, deps: list[str]) -> list[str]:
    entities: list[str] = []
    for item in [subject, value, *deps]:
        norm = _norm(item)
        if norm and len(norm) <= 60 and norm not in entities:
            entities.append(norm)
    return entities


def infer_evidence_source_type(
    content: str,
    requested_type: Optional[SourceType] = None,
    evidence: Optional[str] = None,
) -> tuple[SourceType, Optional[str]]:
    """Determine objective factual SourceType from evidence & source artifact, never from org rank."""
    combined = f"{content} {evidence or ''}".strip()
    ev_out = evidence.strip() if evidence and evidence.strip() else None

    if requested_type is not None and requested_type != SourceType.USER_STATEMENT:
        # Org hierarchy never grants ADMIN_OVERRIDE reliability over facts
        if requested_type == SourceType.ADMIN_OVERRIDE:
            return SourceType.USER_STATEMENT, ev_out
        if requested_type in (
            SourceType.OFFICIAL_OPS_LOG,
            SourceType.CI_CD_PIPELINE,
            SourceType.AUTOMATED_SENSOR,
            SourceType.DOCUMENTATION,
        ) and not ev_out:
            ev_out = content.strip()
        return requested_type, ev_out

    if re.search(
        r"\b(?:official\s+)?(?:deployment|deploy|ops|server|production)\s+logs?\b|\blog\s*[:#]\s*\S+",
        combined,
        flags=re.I,
    ):
        return SourceType.OFFICIAL_OPS_LOG, ev_out or content.strip()
    if re.search(r"\b(?:ci/?cd|github\s+actions|gitlab\s+ci|jenkins|pipeline)\b", combined, flags=re.I):
        return SourceType.CI_CD_PIPELINE, ev_out or content.strip()
    if re.search(r"\b(?:telemetry|prometheus|datadog|monitoring|sensor|healthcheck)\b", combined, flags=re.I):
        return SourceType.AUTOMATED_SENSOR, ev_out or content.strip()
    if re.search(r"\b(?:runbook|official\s+docs?|architecture\s+doc|wiki)\b", combined, flags=re.I):
        return SourceType.DOCUMENTATION, ev_out or content.strip()
    if re.search(r"\b(?:rumor|maybe|heard|guess|slack\s+chat|unverified)\b", combined, flags=re.I):
        return SourceType.UNVERIFIED_CHAT, ev_out

    return SourceType.USER_STATEMENT, ev_out
