# MemoryMesh — Chat Questions & Website Reactions Guide

This document explains how the MemoryMesh **DevOps Memory Assistant** (`Chat` tab and `/api/projects/{project_id}/chat`) classifies inputs and exactly how the UI + backend react to every kind of question or statement.

---

## 1. How Chat Decides: Question (`query`) vs Statement (`ingest`)

Before answering or storing anything, [`is_chat_question`](file:///c:/Users/Lakshya%20Duseja/projects/SNH-2026%2C%20SpectoV/memorymesh/assistant.py) inspects your message:

| Input Pattern | Routed To | Header Pill in Chat | Writes a Memory? |
| :--- | :--- | :--- | :--- |
| Ends with `?` | **Query / Assistant** | `Question` | **No** |
| Starts with a question word/contraction (`what`, `whats`, `what's`, `which`, `who`, `whos`, `when`, `where`, `why`, `how`, `is`, `are`, `do`, `does`, `did`, `can`, `show`, `list`, `tell`, `summarize`, `status`, `history`, etc.) | **Query / Assistant** | `Question` | **No** |
| Embedded question clause (`... proposed which changes ...`, `who joined last`, `what changed`) | **Query / Assistant** | `Question` | **No** |
| Meta-query phrases without a question starter (`latest memory ingested`, `recent memories`, `latest addition to team`, `team members`, `project overview`) | **Query / Assistant** | `Question` | **No** |
| Declarative fact (`"Production uses Python 3.12."`, `"Server A latest memory usage is 16GB."`) | **Gatekeeper Pipeline** (`/ingest`) | `Fact` | **Yes** (unless rejected) |

> [!NOTE]
> Infrastructure statements containing the word `"memory"` (such as `"Server A latest memory usage is 16GB."` or `"latest memory limit is 8GB"`) are explicitly excluded from meta-query matching so they still route to `/ingest` as technical facts.

---

## 2. Questions & Exact Website Reactions

### A. Current Stack & Runtime Questions

| Example Question | Website / UI Reaction |
| :--- | :--- |
| `"What Python version does production use?"` | **Verdict badge:** `CURRENT` (green)<br>**Answer:** Returns the active truth (e.g. `"Production uses Python 3.12."`), plus `Since: <date>`.<br>**Extra sections shown in card:**<br>• **Previous:** Lists any superseded values (`3.14 (valid_from → valid_to)`).<br>• **Provenance:** Shows submitting user, org level & title (`L3 Employee · Software Developer`), effective trust `%`, and timestamp.<br>• **Warnings & Dependency Impacts:** Appears if a dependency claim was flagged `NEEDS_REVIEW` or the tech version is EOL/deprecated. |
| `"what version of python we are using"` (no `?`) | Classified as **Question** -> runs temporal retrieval, matches normalized `runtime:python` memories (even if stored as `"we use latest python in running"` -> resolved to latest stable Python `3.15`), and replies with badge `CURRENT`. |

---

### B. Environment & Context-Scoped Questions

| Example Question | Website / UI Reaction |
| :--- | :--- |
| `"What Python does Server A use in staging?"` | `extract_inline_context` detects `environment: staging`. Memories tagged `production` or `dev` are **excluded**. Returns only `staging` or global memories (`CURRENT`). |
| `"What Python does Server A use in production?"` | Returns only `production` or global facts; never leaks `staging` config. |
| `"What does Server A use in qa?"` (when no `qa` memory exists) | **Verdict badge:** `NO_MATCH`<br>**Answer:** `"I don't have any matching memories for that question and context yet."` |

---

### C. Temporal, History & Future-Scheduled Questions

| Example Question | Website / UI Reaction |
| :--- | :--- |
| `"What Python did Server A use as of 2024-06-01?"` | Parses `as_of = 2024-06-01`, filters `valid_from <= as_of < valid_to`, and answers using the fact that was true **at that past date** (even if later superseded). |
| `"When did Server A migrate to Python 3.12?"` | `is_when_query` enables historical + scheduled inclusion and surfaces the migration event and effective `Since` date. |
| `"Show the full history / timeline of Server A"` | Includes superseded `HISTORICAL` versions alongside `CURRENT` and `SCHEDULED` entries so the full version chain appears in the answer and provenance list. |
| `"What migration is scheduled next month for Server A?"` | `is_future_query` turns on `include_scheduled=True`, allowing `SCHEDULED` future-dated plans (which normally stay separate from `CURRENT` truth) to be returned with badge `SCHEDULED`. |

---

### D. Team, Latest Addition, Hierarchy & Contributor Questions

Handled directly by [`answer_project_meta_question`](file:///c:/Users/Lakshya%20Duseja/projects/SNH-2026%2C%20SpectoV/memorymesh/assistant.py) against project membership, hierarchy, audit logs, and memory provenance:

| Example Question | Website / UI Reaction |
| :--- | :--- |
| `"who is the latest addition to our team for the project this app is maintaining"` | **Verdict badge:** `TEAM_INFO`<br>**Answer:** Names the most recently joined collaborator, email, join timestamp, **4-level role & job title** (e.g. `L3 Employee · Software Developer`), L1 Executive name, total team size, and how many claims they have submitted.<br>Also saves `context_user_id` on the turn for pronoun follow-ups! |
| `"this guy right here proposed which changes and what does he bring to the project"` *(follow-up)* | **Verdict badge:** `CONTRIBUTOR`<br>Resolves `"this guy"` / `"he"` to the member referenced in chat context (or latest non-creator collaborator), then reports:<br>• Counts of `active`, `superseded`, `planned`, `disputed`, and `rejected` claims + disputes resolved<br>• Highlighted list of their contributions & provenance<br>• Any **dependency warnings** triggered by their changes<br>• Any **Rejected claims** section if gatekeepers blocked any of their submissions. |
| `"What changes did Maya CTO propose?"` *(or referencing title/first name/email)* | Matches member by full name, first/last name token (`>= 3` chars), email, or job title (e.g. `CTO`, `Software Developer`) and returns the `CONTRIBUTOR` breakdown above. |
| `"who are the team members in this project?"` | **Verdict badge:** `TEAM_INFO`<br>Lists the entire project roster grouped by the **4-level organizational hierarchy** (`L1 Executive` -> `L2 Manager` -> `L3 Employee` -> `L4 Intern`) with titles & emails, and reiterates that org hierarchy governs permissions while factual truth is decided by evidence, reliability, timestamp, and context. |

---

### E. Latest Ingested Memory & Project Activity Questions

| Example Question | Website / UI Reaction |
| :--- | :--- |
| `"whats the latest memory injested"` | **Does NOT ingest the question.**<br>**Verdict badge:** `PROJECT_STATUS`<br>**Answer:** Returns the single most recently created memory across all statuses (`[CURRENT]`, `[HISTORICAL]`, `[DISPUTED]`, `[REJECTED]`, `[SCHEDULED]`) with confidence %, evidence source type, author, role, timestamp, plus up to 4 earlier entries in `Provenance`. If the project is empty, replies `"No memories have been ingested in <Project> yet."` |
| `"What is the project status / summary?"` | **Verdict badge:** `PROJECT_STATUS`<br>Returns counts (`current`, `planned`, `historical`, `needing review`, `rejected`), recent audit log actions, and lists any `DISPUTED` / `PENDING_VERIFICATION` items under **Warnings**. |

---

### F. Unknown Entities & Blocked / Disputed Memories

| Example Question | Website / UI Reaction |
| :--- | :--- |
| `"What Python version does Server Z use?"` *(never added)* | **Verdict badge:** `NO_MATCH`<br>**Answer:** `"I don't have any memory about 'Server Z' yet. You can teach me below!"` (never guesses or falls back to Server A). |
| Querying when a fact is in **Disputed** state | **Verdict badge:** `DISPUTED` (amber)<br>Shows both competing claims and warns that `L2 Manager` or `L1 Executive` resolution is needed in the **Review Queue** tab. |
| Querying when someone previously tried a false claim (e.g. `Python 3.17`) | **Rejected claims** red callout appears below the answer showing the rejected statement and gatekeeper reason (e.g. `"Python 3.17 exceeds latest known stable release"`). |

---

## 3. Factual Statements in Chat (`Fact` Mode -> Gatekeepers)

When you type a **statement** instead of a question in the Chat box (or submit via **Ingest Memory**), the website runs the full gatekeeper pipeline and automatically refreshes the **Graph**, **Timeline**, **Review Queue**, and **Audit Log** (`mode === 'ingest'`):

| Example Statement + Setup | Reaction & Verdict Badge |
| :--- | :--- |
| `"we use latest python in running"` | **Verdict:** `ACCEPTED`<br>Resolves `"latest python"` against the server Tech Registry (`3.15`) and stores it as `CURRENT`. |
| `"Production uses Python 3.14."` *(by L1 CTO, `Personal Statement 72%`)* | **Verdict:** `ACCEPTED` at **72% baseline** (org rank `L1` does **not** inflate factual reliability). |
| `"Official deployment log shows production uses Python 3.12."` *(by L3 Software Developer, `Official Deployment / Ops Log 95%`)* | **Verdict:** `REPLACED` (green)<br>Objective `95%` log evidence overrides the CTO's `72%` verbal statement. Marks `3.14` as `HISTORICAL` and makes `3.12` `CURRENT`. |
| Reverse order: Developer submits `95%` deployment log first, then CTO types `"Production uses Python 3.14."` (`72%`) | **Verdict:** `DISPUTED` or `REJECTED`<br>Lower-reliability verbal claim from `L1 CTO` does **not** overwrite verified `95%` deployment evidence (`3.12` remains `CURRENT`). |
| `"BillingService depends on Server A running Python 3.10."` followed later by `"Server A migrated to Python 3.12."` | **Verdict:** `REPLACED`<br>Emits an amber **Warnings & Dependency Impacts** box alerting that `BillingService` was flagged `NEEDS_REVIEW`. |
| `"Server A uses Python 3.17."` *(non-existent future release)* | **Verdict:** `REJECTED` (red)<br>Blocked by Tech Registry validation regardless of whether submitted by `L1 Executive` or `L4 Intern`. |
| `"Server A migrated to Python 3.12 tomorrow."` *(with tense `Past`)* | **Verdict:** `REJECTED` (red)<br>Blocked by Date Gatekeeper (`Future-dated` claim unless marked `Planned`). |

---

## 4. Demo Memory Statements to Ingest (Copy-Paste Test Kit)

Use the statements below in **Ingest Memory** or directly inside the **Chat** tab (either with `Source: Auto-detect` or by choosing a specific **Evidence Source**). Pair each batch with the suggested follow-up question to see the website react live.

### Batch 1 — Core Runtime, Context Separation & Dependencies
Ingest these in order:

1. `Server A uses Python 3.10.` *(Env: `Production`, Evidence Source: `Personal Statement (72%)`)*
   - **Expected verdict:** `ACCEPTED` -> `Server A` stores `runtime:python = 3.10` (`CURRENT`).
2. `BillingService depends on Server A running Python 3.10.` *(Env: `Production`)*
   - **Expected verdict:** `ACCEPTED` -> Creates a `DEPENDS_ON` graph link from `BillingService` to `Server A`.
3. `Server A in staging uses Python 3.13.` *(Env: `Staging`)*
   - **Expected verdict:** `COEXISTS` / `ACCEPTED` -> Coexists independently under `environment: staging` without touching `Production`.
4. `Server A migrated to Python 3.12.` *(Env: `Production`)*
   - **Expected verdict:** `REPLACED` -> `Server A` upgrades to `Python 3.12`, marks `3.10` `HISTORICAL`, and flags `BillingService` as `NEEDS_REVIEW` with a **Dependency Warning**.
5. `AuthService uses PostgreSQL 16.4.` *(Env: `Production`, Evidence Source: `Official Documentation (85%)`)*
   - **Expected verdict:** `ACCEPTED` -> Stores `runtime:postgresql = 16.4`.

**Now test these in Chat:**
- `"What Python does Server A use in production?"` -> Answers `3.12` (`Previous: 3.10`), plus dependency warning on `BillingService`.
- `"What Python does Server A use in staging?"` -> Answers `3.13` (context-isolated).
- `"whats the latest memory injested"` -> Does **not** ingest; replies `PROJECT_STATUS` showing `AuthService uses PostgreSQL 16.4.` on top with earlier entries listed.

---

### Batch 2 — Evidence Reliability vs Organizational Hierarchy (CTO vs Developer)
Best tested across two accounts in the same project (`L1 Executive · CTO` vs `L3 Employee · Software Developer`):

1. **As CTO (`L1 Executive`):**
   - Statement: `Production uses Python 3.14.`
   - Evidence Source: `Personal Statement (72% baseline)`
   - **Expected verdict:** `ACCEPTED` at `72%` (`source_type: user_statement`).
2. **As Software Developer (`L3 Employee`):**
   - Statement: `Official deployment log shows production uses Python 3.12.`
   - Evidence Source: `Official Deployment / Ops Log (95%)`
   - Evidence Reference: `deploy-prod-2026-12.log`
   - **Expected verdict:** `REPLACED` -> Official log (`95%`) automatically overrides the CTO's unverified verbal claim (`72%`).

**Now test in Chat:**
- `"What Python version does production use?"` -> Returns `3.12` (`Previous: 3.14`), proving evidence outranks hierarchy.
- `"who are the team members in this project?"` -> Shows `L1 Executive` CTO and `L3 Employee` Software Developer.
- `"Devendra proposed which changes and what does he bring to the project?"` *(replace `Devendra` with your developer's name)* -> Shows `CONTRIBUTOR` breakdown.

---

### Batch 3 — Temporal History, Future Planning & Coexistence/Disputes

| Paste Statement | Settings (`Ingest Memory` / `Chat`) | Expected Verdict & Effect |
| :--- | :--- | :--- |
| `we use latest python in running` | Tense: `Present`, Env: `Production` | `ACCEPTED` -> Auto-resolves `"latest python"` to latest stable `3.15`. |
| `Previously in 2024, Server A used to use Python 3.9.` | Tense: `Past`, Event Date: `2024-01-01` | `HISTORICAL` backfill -> Visible in **Timeline** and `as_of 2024-06-01` queries; does **not** overwrite current `3.12`. |
| `Server A will migrate to Python 3.14.` | Tense: `Planned`, Event Date: *(pick a future date, e.g. next month)* | `SCHEDULED` -> Appears in **Timeline** & future queries; current truth remains untouched. |
| `CacheService TTL is 300 seconds.` *(Account A)* | Tense: `Present`, `Personal Statement (72%)` | `ACCEPTED` -> `CacheService` TTL `300 seconds`. |
| `CacheService TTL is 60 seconds.` *(Account B)* | Tense: `Present`, `Personal Statement (72%)` | `DISPUTED` -> Equal-trust conflict flagged for `L2 Manager` / `L1 Executive` in **Review Queue**. |
| `Server A latest memory usage is 16GB.` | Any | Routed to `/ingest` (`ACCEPTED`), proving `"memory"` hardware facts are not misclassified as meta-queries. |

---

### Batch 4 — Gatekeeper Rejections (Negative Tests)

| Paste Statement | Settings | Expected Verdict & Why |
| :--- | :--- | :--- |
| `Server A uses Python 3.17.` | Tense: `Present` *(even as L1 CTO)* | `REJECTED` -> `Python 3.17` exceeds latest known stable release in Tech Registry. |
| `AuthService runs PostgreSQL 99.0.` | Tense: `Present` | `REJECTED` -> Non-existent database version blocked by Tech Registry. |
| `Server A migrated to Python 3.13.` | Tense: `Past`, Event Date: *(tomorrow's date)* | `REJECTED` -> Future event date is blocked unless marked `Planned`. |

